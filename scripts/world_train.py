"""
Train the Continuous Latent-Space Language World Model (LLWM) combining:
  - CausalTextEncoder (~1/8 main Transformer size: half width & half depth)
  - LeJEPA SIGReg directly on encoder latent representations z
  - ActionEncoder (Inverse Dynamics Model) on consecutive detached latents
  - CausalLatentTransformer (Main Body, AdaLN action conditioning) predicting next latent via MSE
  - CausalTextDecoder (same size as encoder, on top of predictor) decoding latents back to tokens

Configured to match Nanochat's standard model size, batch size, and muP/Power-Lines
scaling laws (`scripts/base_train.py`):
  - Default `--depth=20` (main model_dim=1280, n_head=10; encoder/decoder depth=10, dim=640)
  - At `--depth=26` (~864M main Transformer), encoder & decoder are ~100M each (~1:8 ratio)
  - Default `--device-batch-size=32`, `--total-batch-size=-1` (auto Power-Lines optimal)
  - Default `--target-param-data-ratio=12` (auto computes optimal `num_iterations`)
  - Supports H100/H200 `--fp8` training (with BF16 evaluation/planning via `disable_fp8`)

End-to-end training objective (NO stop-grad on MSE targets):
  L = (1 - sigreg_weight) * MSE(z_hat_{t+1}, z_{t+1})
      + sigreg_weight * SIGReg(z)            [default 0.05]
      + kl_weight * KL(q(a_t|z_t,z_{t+1}))   [default 5e-3]
      + ce_weight * CE(Decoder(z_hat), y)    [default 1.0]

Run from the repo root directory:
  # 1) Prepare ClimbMix shards & Nanochat BPE tokenizer (if not already done):
  python -m nanochat.dataset -n 170
  python -m scripts.tok_train

  # 2) Train standard Nanochat d20 on 1x H200/H100 (H200 141GB+ fits --device-batch-size=64):
  python -m scripts.world_train --fp8 --device-batch-size=64

  # 3) Train ~800M main + ~100M encoder/decoder distributed on 8 GPUs:
  torchrun --standalone --nproc_per_node=8 -m scripts.world_train --depth=26 --fp8

  # 4) Quick CPU smoke test (offline synthetic corpus):
  python -m scripts.world_train --depth=4 --max-seq-len=32 --window-pattern=L \
      --device-batch-size=2 --total-batch-size=64 --num-iterations=10 \
      --eval-every=5 --plan-steps=15 --plan-restarts=2 --sigreg-slices=128 \
      --synthetic-data --no-compile
"""

import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import gc
import json
import math
import time
import argparse
from contextlib import contextmanager
from dataclasses import asdict

try:
    import wandb
except ImportError:
    wandb = None
import torch
import torch.nn as nn
import torch.distributed as dist

from nanochat.common import (
    COMPUTE_DTYPE,
    COMPUTE_DTYPE_REASON,
    DummyWandb,
    autodetect_device_type,
    compute_cleanup,
    compute_init,
    get_base_dir,
    get_peak_flops,
    is_ddp_initialized,
    print0,
    print_banner,
)
from nanochat.flash_attention import HAS_FA3, USE_FA3
from nanochat.gpt import Linear
from nanochat.world_model import LatentWorldModel, WorldModelConfig
from nanochat.planning import DEFAULT_PLAN_PROMPTS, evaluate_planning


# -----------------------------------------------------------------------------
# Offline synthetic fallback (for CPU smoke tests without downloaded ClimbMix/BPE)

_SYNTHETIC_DOCS = [
    "The capital of France is Paris. It is famous for the Eiffel Tower and the Louvre Museum.",
    "The sun rises in the east and sets in the west every single day.",
    "Water freezes at zero degrees Celsius and boils at one hundred degrees Celsius.",
    "Large embedding transformers predict continuous token embeddings instead of discrete logits.",
    "Latent actions compress consecutive token transitions so a world model can plan toward goals.",
    "Sketched isotropic Gaussian regularization prevents representation collapse without stop gradients.",
]


class _SyntheticTokenizer:
    """Minimal offline UTF-8 byte tokenizer matching Nanochat's RustBPETokenizer API."""
    def __init__(self):
        self.bos_token_id = 256
        self._vocab_size = 257

    def get_vocab_size(self) -> int:
        return self._vocab_size

    def get_bos_token_id(self) -> int:
        return self.bos_token_id

    def encode(self, text, prepend=None, append=None, num_threads=1):
        def _enc_one(s: str) -> list[int]:
            ids = list(s.encode("utf-8"))
            if prepend is not None:
                p_id = prepend if isinstance(prepend, int) else self.bos_token_id
                ids.insert(0, p_id)
            if append is not None:
                a_id = append if isinstance(append, int) else self.bos_token_id
                ids.append(a_id)
            return ids

        if isinstance(text, str):
            return _enc_one(text)
        return [_enc_one(s) for s in text]

    def decode(self, ids: list[int]) -> str:
        raw = bytes(int(i) for i in ids if 0 <= int(i) < 256)
        return raw.decode("utf-8", errors="replace")


def synthetic_token_data_loader(tokenizer, B: int, T: int, device="cpu"):
    """Infinite BOS-aligned synthetic token generator matching Nanochat's (x, y, state_dict) API."""
    bos_id = tokenizer.get_bos_token_id()
    encoded_docs = [tokenizer.encode(doc, prepend=bos_id) for doc in _SYNTHETIC_DOCS]
    doc_idx = 0
    step = 0
    row_cap = T + 1
    while True:
        rows = torch.empty((B, row_cap), dtype=torch.long)
        for b in range(B):
            buf: list[int] = []
            while len(buf) < row_cap:
                buf.extend(encoded_docs[doc_idx % len(encoded_docs)])
                doc_idx += 1
            rows[b] = torch.tensor(buf[:row_cap], dtype=torch.long)
        x = rows[:, :-1].to(device)
        y = rows[:, 1:].to(device)
        step += 1
        yield x, y, {"pq_idx": 0, "rg_idx": step, "epoch": 1}


# -----------------------------------------------------------------------------
# FP8 helper (matching Nanochat scripts/base_train.py)

@contextmanager
def disable_fp8(model: nn.Module):
    """Temporarily swap Float8Linear modules with Linear for BF16 evaluation & planning."""
    fp8_locations = []
    for name, module in model.named_modules():
        if "Float8" in type(module).__name__:
            if "." in name:
                parent_name, attr_name = name.rsplit(".", 1)
                parent = model.get_submodule(parent_name)
            else:
                parent = model
                attr_name = name
            fp8_locations.append((parent, attr_name, module))

    if not fp8_locations:
        yield
        return

    for parent, attr_name, fp8_module in fp8_locations:
        linear = Linear(
            fp8_module.in_features,
            fp8_module.out_features,
            bias=fp8_module.bias is not None,
            device="meta",
            dtype=fp8_module.weight.dtype,
        )
        linear.weight = fp8_module.weight
        if fp8_module.bias is not None:
            linear.bias = fp8_module.bias
        setattr(parent, attr_name, linear)

    try:
        yield
    finally:
        for parent, attr_name, fp8_module in fp8_locations:
            setattr(parent, attr_name, fp8_module)


# -----------------------------------------------------------------------------
# Checkpoint helpers

def save_world_checkpoint(checkpoint_dir, step, model_data, optimizer_data, meta_data, rank=0):
    os.makedirs(checkpoint_dir, exist_ok=True)
    if rank == 0:
        model_path = os.path.join(checkpoint_dir, f"model_{step:06d}.pt")
        torch.save(model_data, model_path)
        meta_path = os.path.join(checkpoint_dir, f"meta_{step:06d}.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta_data, f, indent=2)
        print0(f"Saved checkpoint to {model_path}")
    if optimizer_data is not None:
        optim_path = os.path.join(checkpoint_dir, f"optim_{step:06d}_rank{rank:d}.pt")
        torch.save(optimizer_data, optim_path)


def load_world_checkpoint(checkpoint_dir, step, device, load_optimizer=False, rank=0):
    model_path = os.path.join(checkpoint_dir, f"model_{step:06d}.pt")
    model_data = torch.load(model_path, map_location=device)
    optimizer_data = None
    if load_optimizer:
        optim_path = os.path.join(checkpoint_dir, f"optim_{step:06d}_rank{rank:d}.pt")
        optimizer_data = torch.load(optim_path, map_location=device)
    meta_path = os.path.join(checkpoint_dir, f"meta_{step:06d}.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta_data = json.load(f)
    return model_data, optimizer_data, meta_data


def parse_plan_prompts(prompt_specs: list[str], default_horizon: int) -> list[tuple[str, str, int]]:
    """Parse --plan-prompt entries of the form 'PROMPT||GOAL' or 'PROMPT||GOAL||HORIZON'."""
    if not prompt_specs:
        return [(p, g, default_horizon) for (p, g, _) in DEFAULT_PLAN_PROMPTS]
    parsed = []
    for spec in prompt_specs:
        parts = spec.split("||")
        if len(parts) == 2:
            parsed.append((parts[0], parts[1], default_horizon))
        elif len(parts) == 3:
            parsed.append((parts[0], parts[1], int(parts[2])))
        else:
            raise ValueError(f"Expected 'PROMPT||GOAL' or 'PROMPT||GOAL||HORIZON', got: {spec!r}")
    return parsed


def main():
    print_banner()

    parser = argparse.ArgumentParser(
        description="Train Continuous Latent-Space World Model (Causal Encoder + AdaLN Predictor + Causal Decoder + SIGReg)"
    )
    # Logging & runtime
    parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb)")
    parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
    parser.add_argument("--fp8", action="store_true", help="enable FP8 training (requires H100+ GPU)")
    parser.add_argument("--fp8-recipe", type=str, default="tensorwise", choices=["rowwise", "tensorwise"], help="FP8 scaling recipe: tensorwise (faster, recommended) or rowwise")
    parser.add_argument("--compile", action="store_true", help="force torch.compile (auto-enabled on CUDA unless --no-compile)")
    parser.add_argument("--no-compile", action="store_true", help="disable torch.compile")
    parser.add_argument("--synthetic-data", action="store_true", help="use built-in synthetic token corpus for offline smoke tests")

    # Main Nanochat standard Transformer body (matching scripts/base_train.py)
    parser.add_argument("--depth", type=int, default=20, help="depth of the main Transformer model (Nanochat standard: 20; 26 ≈ 800M)")
    parser.add_argument("--aspect-ratio", type=int, default=64, help="model_dim = depth * aspect_ratio")
    parser.add_argument("--head-dim", type=int, default=128, help="target attention head dimension")
    parser.add_argument("--max-seq-len", type=int, default=1024, help="max context length (default: 1024)")
    parser.add_argument("--window-pattern", type=str, default="SSSL", help="sliding window pattern tiled across layers (Nanochat standard: 'SSSL'; use 'L' without FA3)")

    # Causal Encoder & Decoder geometry (same size; defaults to ~1:8 of main Transformer via half depth & half width)
    parser.add_argument("--enc-depth", type=int, default=-1, help="encoder/decoder depth (-1 = auto depth // 2)")
    parser.add_argument("--enc-dim", type=int, default=-1, help="encoder/decoder width (-1 = auto ~model_dim // 2)")
    parser.add_argument("--enc-heads", type=int, default=-1, help="encoder/decoder attention heads (-1 = auto)")
    parser.add_argument("--latent-dim", type=int, default=-1, help="continuous latent dimension (-1 = auto enc_dim)")

    # Latent action encoder geometry
    parser.add_argument("--action-dim", type=int, default=32, help="latent action dim (multiple of 32 for multi-GPU ZeRO-2)")
    parser.add_argument("--idm-hidden", type=int, default=-1, help="action encoder MLP hidden dim (-1 = auto)")
    parser.add_argument("--action-fixed-std", type=float, default=0.15, help="fixed Gaussian smoothing std in ActionEncoder (>0 prevents variance smuggling; <=0 uses learned logstd)")
    parser.add_argument("--action-dropout", type=float, default=0.25, help="sequence-level action dropout (a_t -> 0) during training to learn a fluent a=0 prior")
    parser.add_argument("--rollout-weight", type=float, default=0.5, help="weight on 2-step autoregressive latent rollout loss (0 disables)")
    parser.add_argument("--rollout-batch-frac", type=float, default=0.25, help="fraction of micro-batch used for 2-step rollout loss")
    parser.add_argument("--stop-grad-mse", action="store_true", help="ablation: apply stop-gradient to z_next in MSE target")
    parser.add_argument("--no-action", action="store_true", help="ablation: zero out latent actions into predictor")

    # Losses: MSE (no stop-grad) + LeJEPA SIGReg + KL + end-to-end Decoder CE
    parser.add_argument("--sigreg-weight", type=float, default=0.05, help="LeJEPA SIGReg weight lambda (default: 0.05)")
    parser.add_argument("--sigreg-slices", type=int, default=1024, help="SIGReg random projection slices (LeJEPA default: 1024)")
    parser.add_argument("--sigreg-knots", type=int, default=17, help="SIGReg Epps-Pulley quadrature knots (LeJEPA default: 17)")
    parser.add_argument("--sigreg-tmax", type=float, default=3.0, help="SIGReg quadrature domain [0, t_max] mirrored to [-t_max, t_max]")
    parser.add_argument("--sigreg-group-size", type=int, default=256, help="global sample group size for Epps-Pulley (LeJEPA B=256 regime)")
    parser.add_argument("--sigreg-slice-chunk", type=int, default=128, help="chunk size over SIGReg slices for bounded VRAM")
    parser.add_argument("--kl-weight", type=float, default=5e-3, help="KL divergence weight on action posterior (default: 5e-3)")
    parser.add_argument("--kl-free-bits", type=float, default=0.1, help="KL free bits per action dimension in nats (default: 0.1)")
    parser.add_argument("--kl-warmup-steps", type=int, default=0, help="linear KL warmup steps (0 = full kl-weight from step 0)")
    parser.add_argument("--ce-weight", type=float, default=1.0, help="end-to-end Decoder cross-entropy loss weight (default: 1.0)")
    parser.add_argument("--logit-softcap", type=float, default=15.0, help="Decoder logit softcap value (<= 0 disables)")

    # Training horizon (exact Nanochat base_train.py precedence: num_iterations > target_flops > target_param_data_ratio)
    parser.add_argument("--num-iterations", type=int, default=-1, help="explicit number of optimization steps (-1 = compute from scaling laws)")
    parser.add_argument("--target-flops", type=float, default=-1.0, help="calculate num_iterations to reach target_flops (-1 = disable)")
    parser.add_argument("--target-param-data-ratio", type=float, default=12, help="calculate num_iterations to maintain data:param ratio (Nanochat standard: 12)")
    parser.add_argument("--max-epochs", type=int, default=0, help="hard cap on dataset epochs to prevent overtraining (0 = unlimited, 1 = stop cleanly at end of epoch 1)")

    # Optimization (exact Nanochat standard batch size & scaling laws)
    parser.add_argument("--device-batch-size", type=int, default=32, help="per-device batch size (Nanochat standard: 32; 234GB GPU can use 64 or 128)")
    parser.add_argument("--total-batch-size", type=int, default=-1, help="total batch size in tokens (-1 = auto Power-Lines optimal: 524,288 at d12, 1,048,576 at d20)")
    parser.add_argument("--matrix-lr", type=float, default=0.02, help="Muon LR for Transformer 2D matrices (Nanochat standard: 0.02)")
    parser.add_argument("--embedding-lr", type=float, default=0.2, help="AdamW base LR for encoder token embedding table `wte` (Nanochat standard: 0.2)")
    parser.add_argument("--unembedding-lr", type=float, default=0.004, help="AdamW base LR for decoder `lm_head` (Nanochat standard: 0.004)")
    parser.add_argument("--action-lr", type=float, default=0.002, help="AdamW base LR for ActionEncoder")
    parser.add_argument("--head-lr", type=float, default=0.004, help="AdamW base LR for AdaLN and latent input/output projections")
    parser.add_argument("--scalar-lr", type=float, default=0.5, help="AdamW LR for residual/x0 scalars (Nanochat standard: 0.5)")
    parser.add_argument("--weight-decay", type=float, default=0.28, help="cautious weight decay for Muon at d12 ref (Nanochat standard: 0.28, auto-scaled by T_epoch)")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="global gradient norm clip (<= 0 disables)")
    parser.add_argument("--warmup-steps", type=int, default=40, help="LR linear warmup steps (Nanochat standard: 40)")
    parser.add_argument("--warmdown-ratio", type=float, default=0.65, help="fraction of iterations for LR linear warmdown (Nanochat standard: 0.65)")
    parser.add_argument("--final-lr-frac", type=float, default=0.05, help="final LR as fraction of peak LR (Nanochat standard: 0.05)")
    parser.add_argument("--resume-from-step", type=int, default=-1, help="resume training from checkpoint step (-1 = disable)")

    # Planning evaluation (every 500 steps by default)
    parser.add_argument("--eval-every", type=int, default=500, help="run planning evaluation every N steps (default: 500, -1 = disable)")
    parser.add_argument("--eval-val-batches", type=int, default=4, help="validation batches for teacher-forced diagnostics")
    parser.add_argument("--eval-val-plan-samples", type=int, default=4, help="held-out validation sequences to plan on")
    parser.add_argument("--plan-context-tokens", type=int, default=16, help="context length in tokens for val planning")
    parser.add_argument("--plan-horizon", type=int, default=4, help="number of future token steps to plan")
    parser.add_argument("--plan-goal-tokens", type=int, default=1, help="number of final tokens matched to goal in val planning")
    parser.add_argument("--plan-restarts", type=int, default=4, help="parallel candidate action sequences per plan")
    parser.add_argument("--plan-steps", type=int, default=80, help="Adam optimization steps per plan")
    parser.add_argument("--plan-lr", type=float, default=0.05, help="Adam learning rate for latent action planning")
    parser.add_argument("--plan-prior-weight", type=float, default=0.05, help="Gaussian prior regularization weight during planning (default: 0.05)")
    parser.add_argument("--plan-fluency-weight", type=float, default=0.3, help="CFG self-prior bridging fluency H(p_a, p_0) weight during eval planning (default: 0.3)")
    parser.add_argument("--plan-faithfulness-weight", type=float, default=1.0, help="re-encoding faithfulness MSE weight during eval planning (default: 1.0)")
    parser.add_argument("--plan-goal-ce-margin", type=float, default=0.20, help="per-token goal CE hinge margin during eval planning (default: 0.20)")
    parser.add_argument("--plan-prompt", action="append", default=[], help="custom planning test 'PROMPT||GOAL' or 'PROMPT||GOAL||HORIZON' (repeatable)")

    # Checkpointing & logging
    parser.add_argument("--log-every", type=int, default=10, help="print/log training metrics every N steps")
    parser.add_argument("--save-every", type=int, default=-1, help="save checkpoint every N steps (-1 = only at end)")
    parser.add_argument("--model-tag", type=str, default=None, help="checkpoint directory tag (default: world_d<depth>)")

    args = parser.parse_args()
    user_config = vars(args).copy()

    # -------------------------------------------------------------------------
    # Compute & wandb init
    device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
    master_process = ddp_rank == 0
    synchronize = torch.cuda.synchronize if device_type == "cuda" else lambda: None
    get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else lambda: 0

    if device_type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        gpu_peak_flops = get_peak_flops(gpu_name)
        print0(f"GPU: {gpu_name} | Peak BF16 FLOPS: {gpu_peak_flops:.2e}")
    else:
        gpu_peak_flops = float("inf")
    print0(f"COMPUTE_DTYPE: {COMPUTE_DTYPE} ({COMPUTE_DTYPE_REASON})")

    use_dummy_wandb = args.run == "dummy" or not master_process
    wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project="nanochat-world", name=args.run, config=user_config)

    # Flash Attention status (matching base_train.py)
    if USE_FA3:
        print0("✓ Using Flash Attention 3: efficient, new and awesome.")
    else:
        if HAS_FA3 and COMPUTE_DTYPE != torch.bfloat16:
            print0(f"WARNING: Flash Attention 3 only supports bf16, but COMPUTE_DTYPE={COMPUTE_DTYPE}. Using PyTorch SDPA fallback")
        else:
            print0("WARNING: Flash Attention 3 not available, using PyTorch SDPA fallback")
        if args.window_pattern != "L":
            print0(f"WARNING: SDPA has no native sliding window support (window_pattern='{args.window_pattern}'). Use --window-pattern L if FA3 is unavailable.")

    # -------------------------------------------------------------------------
    # Nanochat original BPE tokenizer (with offline fallback only for --synthetic-data)
    if args.synthetic_data:
        try:
            from nanochat.tokenizer import get_tokenizer
            tokenizer = get_tokenizer()
            print0("Loaded Nanochat BPE tokenizer for --synthetic-data.")
        except Exception:
            tokenizer = _SyntheticTokenizer()
            print0("No trained Nanochat tokenizer found; using offline _SyntheticTokenizer for --synthetic-data.")
    else:
        from nanochat.tokenizer import get_tokenizer
        tokenizer = get_tokenizer()
    vocab_size = tokenizer.get_vocab_size()
    print0(f"Vocab size: {vocab_size:,}")

    # -------------------------------------------------------------------------
    # Build WorldModelConfig via Nanochat meta-device factory (supports d12 scaling reference)
    def build_model_meta(depth: int, use_user_enc_overrides: bool = True) -> LatentWorldModel:
        base_dim = depth * args.aspect_ratio
        head_dim = min(args.head_dim, base_dim) if base_dim >= 64 else 64
        model_dim = ((base_dim + head_dim - 1) // head_dim) * head_dim
        num_heads = model_dim // head_dim
        enc_depth = (None if args.enc_depth <= 0 else args.enc_depth) if use_user_enc_overrides else None
        enc_dim = (None if args.enc_dim <= 0 else args.enc_dim) if use_user_enc_overrides else None
        enc_heads = (None if args.enc_heads <= 0 else args.enc_heads) if use_user_enc_overrides else None
        latent_dim = (None if args.latent_dim <= 0 else args.latent_dim) if use_user_enc_overrides else None
        idm_hidden = (None if args.idm_hidden <= 0 else args.idm_hidden) if use_user_enc_overrides else None
        cfg = WorldModelConfig(
            sequence_len=args.max_seq_len,
            vocab_size=vocab_size,
            n_layer=depth,
            n_head=num_heads,
            n_kv_head=num_heads,
            n_embd=model_dim,
            window_pattern=args.window_pattern,
            enc_n_layer=enc_depth,
            enc_n_embd=enc_dim,
            enc_n_head=enc_heads,
            enc_n_kv_head=enc_heads,
            latent_dim=latent_dim,
            action_dim=args.action_dim,
            idm_hidden=idm_hidden,
            action_fixed_std=args.action_fixed_std,
            action_dropout=args.action_dropout,
            rollout_weight=args.rollout_weight,
            rollout_batch_frac=args.rollout_batch_frac,
            stop_grad_mse=args.stop_grad_mse,
            no_action=args.no_action,
            sigreg_weight=args.sigreg_weight,
            sigreg_num_slices=args.sigreg_slices,
            sigreg_num_knots=args.sigreg_knots,
            sigreg_t_max=args.sigreg_tmax,
            sigreg_group_size=args.sigreg_group_size,
            sigreg_slice_chunk=args.sigreg_slice_chunk,
            kl_weight=args.kl_weight,
            kl_free_bits=args.kl_free_bits,
            ce_weight=args.ce_weight,
            logit_softcap=args.logit_softcap,
        )
        with torch.device("meta"):
            return LatentWorldModel(cfg)

    model = build_model_meta(args.depth, use_user_enc_overrides=True)
    config = model.config
    config_dict = asdict(config)
    print0(f"WorldModelConfig:\n{json.dumps(config_dict, indent=2)}")
    model.to_empty(device=device)
    model.init_weights()

    # Parameter breakdown
    pcounts = model.num_scaling_params()
    pred_pct = 100.0 * pcounts["predictor_total"] / pcounts["total"]
    enc_ratio = pcounts["encoder_matrices"] / max(pcounts["predictor_matrices"], 1)
    print0("Parameter counts:")
    for k, v in pcounts.items():
        pct = 100.0 * v / pcounts["total"]
        print0(f"  {k:24s}: {v:12,} ({pct:5.1f}%)")
    print0(
        f"Main Predictor: {pcounts['predictor_total']:,} ({pred_pct:.1f}%) | "
        f"Encoder: {pcounts['encoder_total']:,} | Decoder: {pcounts['decoder_total']:,} | "
        f"Enc/Pred matrix ratio: {enc_ratio:.3f} (target 1/8 = 0.125)"
    )

    # Checkpointing setup
    base_dir = get_base_dir()
    output_dirname = args.model_tag if args.model_tag else f"world_d{args.depth}"
    checkpoint_dir = os.path.join(base_dir, "world_checkpoints", output_dirname)
    resuming = args.resume_from_step != -1
    if resuming:
        print0(f"Resuming from step {args.resume_from_step} in {checkpoint_dir}")
        model_data, optimizer_data, meta_data = load_world_checkpoint(
            checkpoint_dir, args.resume_from_step, device, load_optimizer=True, rank=ddp_rank
        )
        model_data = {k.removeprefix("_orig_mod."): v for k, v in model_data.items()}
        model.load_state_dict(model_data, strict=True, assign=True)
        del model_data

    # -------------------------------------------------------------------------
    # Optional FP8 training on H100+ (before torch.compile, matching base_train.py)
    if args.fp8:
        if device_type != "cuda":
            print0("Warning: FP8 training requires CUDA, ignoring --fp8 flag")
        else:
            from nanochat.fp8 import Float8LinearConfig, convert_to_float8_training

            def fp8_module_filter(mod: nn.Module, fqn: str) -> bool:
                if not isinstance(mod, nn.Linear):
                    return False
                if fqn.endswith("lm_head"):
                    return False
                if mod.in_features % 16 != 0 or mod.out_features % 16 != 0:
                    return False
                if min(mod.in_features, mod.out_features) < 128:
                    return False
                return True

            fp8_config = Float8LinearConfig.from_recipe_name(args.fp8_recipe)
            num_linear = sum(1 for m in model.modules() if isinstance(m, nn.Linear))
            convert_to_float8_training(model, config=fp8_config, module_filter_fn=fp8_module_filter)
            num_fp8 = sum(1 for m in model.modules() if "Float8" in type(m).__name__)
            print0(f"✓ FP8 training enabled ({args.fp8_recipe} scaling) - converted {num_fp8}/{num_linear} linear layers")

    orig_model = model
    should_compile = (args.compile or (device_type == "cuda" and not args.no_compile)) and not args.no_compile
    if should_compile:
        print0("Compiling model with torch.compile(dynamic=False)...")
        model = torch.compile(model, dynamic=False)

    # -------------------------------------------------------------------------
    # Nanochat scaling laws (exact base_train.py formulas for batch size, LR, WD, horizon)
    def get_scaling_params(m: LatentWorldModel) -> int:
        pc = m.num_scaling_params()
        return (
            pc["encoder_matrices"] + pc["encoder_proj"]
            + pc["predictor_matrices"] + pc["predictor_ada"] + pc["predictor_proj"]
            + pc["decoder_matrices"] + pc["decoder_proj"]
        )

    num_scaling_params = get_scaling_params(orig_model)
    flops_per_token = orig_model.estimate_flops()
    print0(f"Estimated FLOPs per token: {flops_per_token:e}")

    ratio_for_scaling = args.target_param_data_ratio if args.target_param_data_ratio > 0 else 12.0
    target_tokens = int(ratio_for_scaling * num_scaling_params)

    d12_ref = build_model_meta(12, use_user_enc_overrides=False)
    D_REF = ratio_for_scaling * get_scaling_params(d12_ref)
    B_REF = 2 ** 19  # 524,288 tokens (Nanochat d12 reference batch size)

    # 1) Optimal total batch size via Power Lines (B_opt ~ D^0.383)
    total_batch_size = args.total_batch_size
    if total_batch_size == -1:
        batch_size_ratio = target_tokens / D_REF
        predicted_batch_size = B_REF * (batch_size_ratio ** 0.383)
        total_batch_size = 2 ** round(math.log2(predicted_batch_size))
        print0(f"Auto-computed optimal batch size: {total_batch_size:,} tokens")

    # Ensure total_batch_size is compatible with micro-batch size
    tokens_per_fwdbwd = args.device_batch_size * args.max_seq_len
    world_tokens_per_fwdbwd = tokens_per_fwdbwd * ddp_world_size
    if total_batch_size < world_tokens_per_fwdbwd:
        total_batch_size = world_tokens_per_fwdbwd
        print0(f"Adjusted total_batch_size up to minimum micro-batch size: {total_batch_size:,} tokens")
    assert total_batch_size % world_tokens_per_fwdbwd == 0, (
        f"total_batch_size ({total_batch_size:,}) must be a multiple of "
        f"device_batch_size * max_seq_len * world_size ({world_tokens_per_fwdbwd:,})"
    )
    grad_accum_steps = total_batch_size // world_tokens_per_fwdbwd
    print0(
        f"Tokens / micro-batch / rank: {args.device_batch_size} x {args.max_seq_len} = {tokens_per_fwdbwd:,} | "
        f"Total batch: {total_batch_size:,} tokens => grad_accum_steps={grad_accum_steps}"
    )

    # 2) Batch size LR scaling: eta ~ sqrt(B / B_REF)
    batch_ratio = total_batch_size / B_REF
    batch_lr_scale = batch_ratio ** 0.5 if batch_ratio != 1.0 else 1.0
    if batch_lr_scale != 1.0:
        print0(f"Scaling LRs by {batch_lr_scale:.4f} for batch size {total_batch_size:,} (reference: {B_REF:,})")

    # 3) Weight decay T_epoch scaling: lambda = lambda_ref * sqrt(B / B_REF) * (D_REF / D)
    weight_decay_scaled = args.weight_decay * math.sqrt(total_batch_size / B_REF) * (D_REF / target_tokens)
    if weight_decay_scaled != args.weight_decay:
        print0(f"Scaling weight decay from {args.weight_decay:.6f} to {weight_decay_scaled:.6f} for depth {args.depth}")

    # 4) Number of optimization iterations (exact Nanochat precedence)
    assert args.num_iterations > 0 or args.target_param_data_ratio > 0 or args.target_flops > 0
    if args.num_iterations > 0:
        num_iterations = args.num_iterations
        print0(f"Using user-provided number of iterations: {num_iterations:,}")
    elif args.target_flops > 0:
        num_iterations = round(args.target_flops / (flops_per_token * total_batch_size))
        print0(f"Calculated number of iterations from target FLOPs: {num_iterations:,}")
    else:
        num_iterations = target_tokens // total_batch_size
        print0(f"Calculated number of iterations from target data:param ratio: {num_iterations:,}")
    total_tokens = total_batch_size * num_iterations
    print0(f"Total number of training tokens: {total_tokens:,}")
    print0(f"Tokens : Scaling params ratio: {total_tokens / num_scaling_params:.2f}")
    print0(f"Total training FLOPs estimate: {flops_per_token * total_tokens:e}")

    # -------------------------------------------------------------------------
    # Optimizer & GradScaler
    optimizer = orig_model.setup_optimizer(
        matrix_lr=args.matrix_lr * batch_lr_scale,
        embedding_lr=args.embedding_lr * batch_lr_scale,
        unembedding_lr=args.unembedding_lr * batch_lr_scale,
        action_lr=args.action_lr * batch_lr_scale,
        head_lr=args.head_lr * batch_lr_scale,
        scalar_lr=args.scalar_lr * batch_lr_scale,
        weight_decay=weight_decay_scaled,
    )
    if resuming:
        optimizer.load_state_dict(optimizer_data)
        del optimizer_data

    scaler = torch.amp.GradScaler() if COMPUTE_DTYPE == torch.float16 else None

    # -------------------------------------------------------------------------
    # Nanochat Original Token DataLoaders (or offline synthetic fallback)
    dataloader_resume_state_dict = None if not resuming else meta_data.get("dataloader_state_dict")
    if args.synthetic_data:
        print0("Using synthetic offline token corpus (--synthetic-data).")
        train_loader = synthetic_token_data_loader(tokenizer, args.device_batch_size, args.max_seq_len, device=device)
        build_val_loader = lambda: ((vx, vy) for vx, vy, _ in synthetic_token_data_loader(tokenizer, args.device_batch_size, args.max_seq_len, device=device))
    else:
        from nanochat.dataloader import (
            tokenizing_distributed_data_loader_bos_bestfit,
            tokenizing_distributed_data_loader_with_state_bos_bestfit,
        )
        train_loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
            tokenizer, args.device_batch_size, args.max_seq_len, split="train",
            device=device, resume_state_dict=dataloader_resume_state_dict,
        )
        build_val_loader = lambda: tokenizing_distributed_data_loader_bos_bestfit(
            tokenizer, args.device_batch_size, args.max_seq_len, split="val",
            device=device,
        )

    x, y, dataloader_state_dict = next(train_loader)
    plan_prompts = parse_plan_prompts(args.plan_prompt, args.plan_horizon)

    # Schedules (matching Nanochat base_train.py)
    def get_lr_multiplier(it: int) -> float:
        warmup_iters = max(1, args.warmup_steps)
        warmdown_iters = max(1, round(args.warmdown_ratio * num_iterations))
        if it < warmup_iters:
            return (it + 1) / warmup_iters
        if it <= num_iterations - warmdown_iters:
            return 1.0
        progress = (num_iterations - it) / warmdown_iters
        return progress * 1.0 + (1.0 - progress) * args.final_lr_frac

    def get_muon_momentum(it: int) -> float:
        warmdown_iters = max(1, round(args.warmdown_ratio * num_iterations))
        warmdown_start = num_iterations - warmdown_iters
        if it < 400:
            frac = it / 400.0
            return (1.0 - frac) * 0.85 + frac * 0.97
        if it >= warmdown_start:
            progress = (it - warmdown_start) / warmdown_iters
            return 0.97 * (1.0 - progress) + 0.90 * progress
        return 0.97

    def get_weight_decay(it: int) -> float:
        return weight_decay_scaled * 0.5 * (1.0 + math.cos(math.pi * it / max(num_iterations, 1)))

    def get_kl_weight(it: int) -> float:
        if args.kl_warmup_steps <= 0:
            return args.kl_weight
        return args.kl_weight * min(1.0, (it + 1) / args.kl_warmup_steps)

    # Loop state
    if not resuming:
        step = 0
        total_training_time = 0.0
        last_plan_mse = None
    else:
        step = meta_data["step"]
        total_training_time = meta_data.get("loop_state", {}).get("total_training_time", 0.0)
        last_plan_mse = meta_data.get("last_plan_mse", None)

    # Reusable 0D tensor for kl_weight so torch.compile never recompiles during KL warmup
    kl_w_tensor = torch.empty((), device=device, dtype=torch.float32)

    # -------------------------------------------------------------------------
    # Main Training Loop
    while True:
        hit_max_epochs = (
            args.max_epochs > 0
            and isinstance(dataloader_state_dict, dict)
            and dataloader_state_dict.get("epoch", 1) > args.max_epochs
        )
        last_step = (step == num_iterations) or hit_max_epochs
        if hit_max_epochs and step < num_iterations:
            print0(f"Reached --max-epochs={args.max_epochs} at step {step}; finishing cleanly without overtraining.")
        flops_so_far = flops_per_token * total_batch_size * step

        # Planning evaluation every `--eval-every` steps (default 500)
        if args.eval_every > 0 and (last_step or step % args.eval_every == 0):
            if master_process:
                print0(f"\n--- Planning Evaluation @ step {step:05d} ---")
                val_loader = build_val_loader()
                with disable_fp8(orig_model):
                    eval_out = evaluate_planning(
                        orig_model,
                        tokenizer=tokenizer,
                        val_loader=val_loader,
                        prompts=plan_prompts,
                        val_batches=args.eval_val_batches,
                        val_plan_samples=args.eval_val_plan_samples,
                        plan_context_tokens=args.plan_context_tokens,
                        plan_horizon=args.plan_horizon,
                        plan_goal_tokens=args.plan_goal_tokens,
                        plan_restarts=args.plan_restarts,
                        plan_steps=args.plan_steps,
                        plan_lr=args.plan_lr,
                        plan_prior_weight=args.plan_prior_weight,
                        plan_fluency_weight=args.plan_fluency_weight,
                        plan_faithfulness_weight=args.plan_faithfulness_weight,
                        plan_goal_ce_margin=args.plan_goal_ce_margin,
                        verbose=True,
                    )
                em = eval_out["metrics"]
                last_plan_mse = em.get("val/plan_final_goal_mse", em.get("plan/prompt_final_goal_ce"))
                summary = " | ".join(f"{k}={v:.4f}" for k, v in em.items())
                print0(f"Step {step:05d} Eval Summary | {summary}\n")
                wandb_run.log({"step": step, "total_training_flops": flops_so_far, **em})
            if is_ddp_initialized():
                dist.barrier()
            model.train()

        # Checkpointing
        if last_step or (step > 0 and step != args.resume_from_step and args.save_every > 0 and step % args.save_every == 0):
            save_world_checkpoint(
                checkpoint_dir,
                step,
                orig_model.state_dict(),
                optimizer.state_dict(),
                {
                    "step": step,
                    "last_plan_mse": last_plan_mse,
                    "model_config": config_dict,
                    "user_config": user_config,
                    "device_batch_size": args.device_batch_size,
                    "max_seq_len": args.max_seq_len,
                    "total_batch_size": total_batch_size,
                    "dataloader_state_dict": dataloader_state_dict,
                    "loop_state": {"total_training_time": total_training_time},
                },
                rank=ddp_rank,
            )

        if last_step:
            break

        # Single optimization step
        synchronize()
        t0 = time.time()
        kl_w = get_kl_weight(step)
        kl_w_tensor.fill_(kl_w)
        accum_metrics = None

        for _ in range(grad_accum_steps):
            loss, m = model(x, y, kl_weight=kl_w_tensor, sample_action=True)
            if accum_metrics is None:
                accum_metrics = {k: v.clone() for k, v in m.items()}
            else:
                for k in accum_metrics:
                    accum_metrics[k] = accum_metrics[k] + m[k]

            scaled_loss = loss / grad_accum_steps
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            x, y, dataloader_state_dict = next(train_loader)

        for k in accum_metrics:
            accum_metrics[k] = (accum_metrics[k] / grad_accum_steps).item()

        # Update optimizer schedules
        lrm = get_lr_multiplier(step)
        muon_momentum = get_muon_momentum(step)
        muon_wd = get_weight_decay(step)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lrm
            if group["kind"] == "muon":
                group["momentum"] = muon_momentum
                group["weight_decay"] = muon_wd

        if scaler is not None:
            scaler.unscale_(optimizer)
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(orig_model.parameters(), args.grad_clip)
            if is_ddp_initialized():
                for v in scaler._found_inf_per_device(optimizer).values():
                    dist.all_reduce(v, op=dist.ReduceOp.MAX)
            scaler.step(optimizer)
            scaler.update()
        else:
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(orig_model.parameters(), args.grad_clip)
            optimizer.step()

        orig_model.zero_grad(set_to_none=True)
        synchronize()
        dt = time.time() - t0
        if step > 2:
            total_training_time += dt

        if step % args.log_every == 0 or step == num_iterations - 1:
            tok_per_sec = int(total_batch_size / max(dt, 1e-6))
            mfu = 100.0 * (flops_per_token * total_batch_size / max(dt, 1e-6)) / (gpu_peak_flops * ddp_world_size)
            print0(
                f"step {step:05d}/{num_iterations:05d} | "
                f"tot={accum_metrics['total_loss']:.4f} | "
                f"mse={accum_metrics['pred_mse']:.4f} | "
                f"r_mse={accum_metrics['rollout_mse']:.4f} | "
                f"ce={accum_metrics['ce_loss']:.4f} | "
                f"sigreg={accum_metrics['sigreg']:.4f} | "
                f"kl={accum_metrics['kl_raw']:.3f} | "
                f"cos={accum_metrics['pred_cos']:.3f} | "
                f"z_bt_std={accum_metrics['z_bt_std']:.3f} | "
                f"a_norm={accum_metrics['action_norm']:.3f} | "
                f"dt={dt * 1000:.1f}ms | tok/s={tok_per_sec:,} | mfu={mfu:.1f}%"
            )
            wandb_run.log({
                "step": step,
                "total_training_flops": flops_so_far,
                "train/lrm": lrm,
                "train/kl_weight": kl_w,
                "train/dt": dt,
                "train/tok_per_sec": tok_per_sec,
                "train/mfu": mfu,
                **{f"train/{k}": v for k, v in accum_metrics.items()},
            })

        first_step = (step == 0) or (resuming and step == args.resume_from_step)
        step += 1
        if first_step and device_type == "cuda":
            gc.collect()
            gc.freeze()
            gc.disable()
        elif step % 5000 == 0 and device_type == "cuda":
            gc.collect()

    print0(f"Peak memory usage: {get_max_memory() / 1024 / 1024:.2f} MiB")
    print0(f"Total training time: {total_training_time / 60:.2f}m")
    wandb_run.finish()
    compute_cleanup()


if __name__ == "__main__":
    main()
