"""
Byte-level distributed dataloader for ClimbMix pretraining data.

Converts UTF-8 text documents from nanochat's ClimbMix parquet shards directly
into raw byte sequences (0..255) with a dedicated BOS byte token (256), using
BOS-aligned best-fit packing so every row has exact length `L_bytes` (a multiple
of the encoder's total downsampling stride) with 100% utilization (no padding).
"""

import torch
import pyarrow.parquet as pq

from nanochat.common import get_dist_info
from nanochat.dataset import list_parquet_files

BOS_BYTE = 256
BYTE_VOCAB_SIZE = 257  # 0..255 raw UTF-8 bytes + 256 = BOS


def encode_text_to_bytes(text: str, prepend_bos: bool = True) -> list[int]:
    """Encode a UTF-8 string into byte IDs in [0, 256]."""
    raw = list(text.encode("utf-8"))
    if prepend_bos:
        return [BOS_BYTE] + raw
    return raw


def decode_bytes_to_text(byte_ids) -> str:
    """Decode a sequence/tensor of byte IDs in [0, 256] back to a UTF-8 string."""
    if isinstance(byte_ids, torch.Tensor):
        byte_ids = byte_ids.detach().cpu().tolist()
    raw = bytes(int(b) for b in byte_ids if 0 <= int(b) < 256)
    return raw.decode("utf-8", errors="replace")


def align_bytes(byte_ids: list[int], stride: int, pad_left: bool = True, pad_id: int = BOS_BYTE) -> list[int]:
    """Pad a byte sequence to a positive multiple of `stride`."""
    if len(byte_ids) == 0:
        return [pad_id] * stride
    rem = len(byte_ids) % stride
    if rem == 0:
        return list(byte_ids)
    pad_len = stride - rem
    if pad_left:
        return [pad_id] * pad_len + list(byte_ids)
    return list(byte_ids) + [pad_id] * pad_len


def _document_batches(split, resume_state_dict, batch_size, data_dir=None):
    """
    Infinite iterator over document batches (list of text strings) from ClimbMix
    parquet files, with DDP sharding and approximate resume support.
    """
    ddp, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()

    warn_on_legacy = ddp_rank == 0 and split == "train"
    parquet_paths = list_parquet_files(data_dir=data_dir, warn_on_legacy=warn_on_legacy)
    assert len(parquet_paths) != 0, (
        "No dataset parquet files found. Download ClimbMix shards with:\n"
        "  python -m nanochat.dataset -n 8"
    )
    if len(parquet_paths) == 1:
        # Allow single-shard local smoke testing without failing
        selected_paths = parquet_paths
    else:
        selected_paths = parquet_paths[:-1] if split == "train" else parquet_paths[-1:]

    resume_pq_idx = resume_state_dict["pq_idx"] if resume_state_dict is not None else 0
    resume_rg_idx = resume_state_dict["rg_idx"] if resume_state_dict is not None else None
    resume_epoch = resume_state_dict.get("epoch", 1) if resume_state_dict is not None else 1
    first_pass = True
    epoch = resume_epoch

    while True:
        pq_idx = resume_pq_idx if first_pass else 0
        while pq_idx < len(selected_paths):
            filepath = selected_paths[pq_idx]
            pf = pq.ParquetFile(filepath)
            if first_pass and (resume_rg_idx is not None) and (pq_idx == resume_pq_idx):
                base_idx = resume_rg_idx // ddp_world_size
                base_idx += 1
                rg_idx = base_idx * ddp_world_size + ddp_rank
                if rg_idx >= pf.num_row_groups:
                    pq_idx += 1
                    continue
                resume_rg_idx = None
            else:
                rg_idx = ddp_rank
            while rg_idx < pf.num_row_groups:
                rg = pf.read_row_group(rg_idx)
                batch = rg.column("text").to_pylist()
                for i in range(0, len(batch), batch_size):
                    yield batch[i:i + batch_size], (pq_idx, rg_idx, epoch)
                rg_idx += ddp_world_size
            pq_idx += 1
        first_pass = False
        epoch += 1


def byte_distributed_data_loader_with_state_bos_bestfit(
    B: int,
    L_bytes: int,
    split: str,
    stride: int = 8,
    doc_batch_size: int = 128,
    device="cuda",
    resume_state_dict=None,
    buffer_size: int = 1000,
    data_dir=None,
):
    """
    BOS-aligned best-fit byte dataloader over ClimbMix parquet shards.

    Yields:
        bytes_batch: LongTensor of shape (B, L_bytes) with values in [0, 256]
        state_dict: dict with pq_idx, rg_idx, epoch for checkpoint resumption
    """
    assert split in ["train", "val"], "split must be 'train' or 'val'"
    assert L_bytes % stride == 0, f"L_bytes ({L_bytes}) must be divisible by stride ({stride})"

    batches = _document_batches(split, resume_state_dict, doc_batch_size, data_dir=data_dir)
    doc_buffer: list[list[int]] = []
    pq_idx, rg_idx, epoch = 0, 0, 1

    def refill_buffer():
        nonlocal pq_idx, rg_idx, epoch
        doc_batch, (pq_idx, rg_idx, epoch) = next(batches)
        for text in doc_batch:
            if text:
                doc_buffer.append(encode_text_to_bytes(text, prepend_bos=True))

    device_obj = torch.device(device)
    use_cuda = device_obj.type == "cuda"
    cpu_buffer = torch.empty((B, L_bytes), dtype=torch.long, pin_memory=use_cuda)
    device_buffer = torch.empty((B, L_bytes), dtype=torch.long, device=device_obj)

    while True:
        for row_idx in range(B):
            pos = 0
            while pos < L_bytes:
                while len(doc_buffer) < buffer_size:
                    refill_buffer()

                remaining = L_bytes - pos
                best_idx = -1
                best_len = 0
                for i, doc in enumerate(doc_buffer):
                    doc_len = len(doc)
                    if doc_len <= remaining and doc_len > best_len:
                        best_idx = i
                        best_len = doc_len

                if best_idx >= 0:
                    doc = doc_buffer.pop(best_idx)
                    doc_len = len(doc)
                    cpu_buffer[row_idx, pos:pos + doc_len] = torch.tensor(doc, dtype=torch.long)
                    pos += doc_len
                else:
                    shortest_idx = min(range(len(doc_buffer)), key=lambda i: len(doc_buffer[i]))
                    doc = doc_buffer.pop(shortest_idx)
                    cpu_buffer[row_idx, pos:pos + remaining] = torch.tensor(doc[:remaining], dtype=torch.long)
                    pos += remaining

        state_dict = {"pq_idx": pq_idx, "rg_idx": rg_idx, "epoch": epoch}
        device_buffer.copy_(cpu_buffer, non_blocking=use_cuda)
        yield device_buffer, state_dict


def byte_distributed_data_loader_bos_bestfit(*args, **kwargs):
    """Helper that omits state_dict from yields."""
    for bytes_batch, _ in byte_distributed_data_loader_with_state_bos_bestfit(*args, **kwargs):
        yield bytes_batch


def synthetic_byte_data_loader(B: int, L_bytes: int, stride: int = 8, device="cpu"):
    """
    Lightweight deterministic text byte loader for offline smoke tests when
    ClimbMix parquet shards are not yet downloaded locally.
    """
    assert L_bytes % stride == 0
    corpus = [
        "The capital of France is Paris. It is famous for the Eiffel Tower and rich history.",
        "The sun rises in the east and sets in the west across the quiet ocean horizon.",
        "Water freezes at zero degrees Celsius and boils at one hundred degrees Celsius.",
        "Once upon a time there was a wise king who ruled a peaceful mountain valley.",
        "Machine learning models compress raw byte sequences into semantic word representations.",
        "Planning in latent space allows a world model to choose actions that reach a goal.",
    ]
    encoded = [encode_text_to_bytes(s, prepend_bos=True) for s in corpus]
    device_obj = torch.device(device)
    step = 0
    while True:
        rows = torch.empty((B, L_bytes), dtype=torch.long)
        for b in range(B):
            buf = []
            idx = (step * B + b) % len(encoded)
            while len(buf) < L_bytes:
                buf.extend(encoded[idx])
                idx = (idx + 1) % len(encoded)
            rows[b] = torch.tensor(buf[:L_bytes], dtype=torch.long)
        step += 1
        yield rows.to(device_obj), {"pq_idx": 0, "rg_idx": step, "epoch": 1}
