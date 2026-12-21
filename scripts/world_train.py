"""
Train the Byte-Level Latent-Action World Model on ClimbMix byte sequences.

Run from the nanochat root directory:
  # 1) Download ClimbMix shards (e.g. 16 train shards + val shard):
  python -m nanochat.dataset -n 16

  # 2) Train on single GPU:
  python -m scripts.world_train --depth=12 --device-batch-size=16 --total-batch-size=65536

  # 3) Train distributed on 8 GPUs:
  torchrun --standalone --nproc_per_node=8 -m scripts.world_train --depth=12

  # 4) Quick CPU smoke test (offline synthetic corpus or downloaded ClimbMix):
  python -m scripts.world_train --depth=4 --max-word-len=32 --device-batch-size=2 \
      --total-batch-size=64 --num-iterations=10 --eval-every=5 --plan-steps=15 \
      --plan-restarts=2 --synthetic-data
"""

import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import gc
import json
import math
import time
import argparse
from dataclasses import asdict

import wandb
import torch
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
from nanochat.byte_dataloader import (
    byte_distributed_data_loader_bos_bestfit,
    byte_distributed_data_loader_with_state_bos_bestfit,
    synthetic_byte_data_loader,
)
from nanochat.world_model import ByteWorldModel, WorldModelConfig
from nanochat.planning import DEFAULT_PLAN_PROMPTS, evaluate_planning


def save_world_checkpoint(checkpoint_dir, step, model_data, optimizer_data, meta_data, rank=0):
    """Tokenizer-free checkpoint saver matching nanochat's checkpoint layout."""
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


def parse_strides(s: str) -> tuple[int, ...]:
    parts = [int(x.strip()) for x in s.split(",") if x.strip()]
    assert len(parts) >= 1 and all(p >= 1 for p in parts), f"Invalid --encoder-strides: {s}"
    return tuple(parts)


def parse_plan_prompts(prompt_specs: list[str], default_horizon: int) -> list[tuple[str, str, int]]:
    """
    Parse --plan-prompt entries of the form 'PROMPT||GOAL' or 'PROMPT||GOAL||HORIZON'.
    """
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

    parser = argparse.ArgumentParser(description="Train Byte-Level Latent-Action World Model on ClimbMix")
    # Logging & runtime
    parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb)")
    parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
    parser.add_argument("--compile", action="store_true", help="force torch.compile (auto-enabled on CUDA unless --no-compile)")
    parser.add_argument("--no-compile", action="store_true", help="disable torch.compile")
    parser.add_argument("--data-dir", type=str, default=None, help="optional override for ClimbMix parquet directory")
    parser.add_argument("--synthetic-data", action="store_true", help="use built-in synthetic byte corpus for offline smoke tests")

    # Main Transformer body (carries the bulk of parameters)
    parser.add_argument("--depth", type=int, default=12, help="depth of the main causal Transformer")
    parser.add_argument("--aspect-ratio", type=int, default=64, help="model_dim = depth * aspect_ratio")
    parser.add_argument("--head-dim", type=int, default=128, help="attention head dimension (nudged if model_dim smaller)")
    parser.add_argument("--window-pattern", type=str, default="L", help="sliding window pattern ('L' for full causal context, or e.g. 'SSSL' on FA3)")

    # Byte encoder / decoder / action encoder geometry
    parser.add_argument("--encoder-strides", type=str, default="2,2,2", help="comma-separated causal conv strides (default 2,2,2 -> 8 bytes/word)")
    parser.add_argument("--max-word-len", type=int, default=256, help="context length in downsampled word-level latents")
    parser.add_argument("--latent-dim", type=int, default=-1, help="word latent dim (-1 = match Transformer width n_embd)")
    parser.add_argument("--action-dim", type=int, default=32, help="latent action dim (multiple of 32 for multi-GPU ZeRO-2)")
    parser.add_argument("--enc-base-dim", type=int, default=-1, help="starting byte-level encoder conv width; widens up to n_embd (-1 = auto ~n_embd//4)")
    parser.add_argument("--idm-hidden", type=int, default=-1, help="action encoder MLP hidden dim (-1 = auto)")

    # Loss & regularization (SIGReg arXiv:2511.08544 + free-bits KL)
    parser.add_argument("--pred-weight", type=float, default=1.0, help="MSE next-word prediction loss weight")
    parser.add_argument("--no-sigreg", action="store_true", help="disable SIGReg and apply stop-grad to MSE target z_next.detach()")
    parser.add_argument("--sigreg-weight", type=float, default=0.05, help="SIGReg weight lambda (LeJEPA default: 0.05)")
    parser.add_argument("--sigreg-slices", type=int, default=1024, help="SIGReg random projection slices (LeJEPA default: 1024)")
    parser.add_argument("--sigreg-knots", type=int, default=17, help="SIGReg Epps-Pulley quadrature knots (LeJEPA default: 17)")
    parser.add_argument("--sigreg-tmax", type=float, default=3.0, help="SIGReg quadrature domain [0, t_max] mirrored to [-t_max, t_max]")
    parser.add_argument("--sigreg-group-size", type=int, default=256, help="sample group size for Epps-Pulley (LeJEPA B=256 regime)")
    parser.add_argument("--sigreg-slice-chunk", type=int, default=128, help="chunk size over SIGReg slices for bounded VRAM")
    parser.add_argument("--kl-weight", type=float, default=1e-3, help="KL divergence weight on action posterior (default: 1e-3)")
    parser.add_argument("--kl-free-bits", type=float, default=0.1, help="KL free bits per action dimension in nats (default: 0.1)")
    parser.add_argument("--kl-warmup-steps", type=int, default=0, help="linear KL warmup steps (0 = full kl-weight from step 0)")
    parser.add_argument("--recon-weight", type=float, default=1.0, help="decoder byte cross-entropy loss weight on predictor outputs")
    parser.add_argument("--enc-recon-weight", type=float, default=0.5, help="shared-decoder byte CE loss weight directly on encoder latents z")
    parser.add_argument("--recon-trunk-scale", type=float, default=0.05, help="scale of decoder gradient flowing back into predictor/encoder (0 = detached)")
    parser.add_argument("--detach-decoder", action="store_true", help="shorthand for --recon-trunk-scale=0.0")

    # Optimization & training horizon
    parser.add_argument("--num-iterations", type=int, default=5000, help="number of optimization steps")
    parser.add_argument("--device-batch-size", type=int, default=16, help="per-device batch size (sequences)")
    parser.add_argument("--total-batch-size", type=int, default=65536, help="total batch size in word-level steps across all ranks and grad accum")
    parser.add_argument("--matrix-lr", type=float, default=0.02, help="Muon LR for Transformer 2D matrices")
    parser.add_argument("--conv-lr", type=float, default=0.001, help="AdamW base LR for encoder, decoder, and action encoder (scaled by (n_embd/768)^-0.5)")
    parser.add_argument("--head-lr", type=float, default=0.004, help="AdamW LR for Transformer I/O projections")
    parser.add_argument("--scalar-lr", type=float, default=0.5, help="AdamW LR for residual/x0 scalars")
    parser.add_argument("--weight-decay", type=float, default=0.05, help="cautious weight decay for Muon")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="global gradient norm clip (<= 0 disables)")
    parser.add_argument("--warmup-steps", type=int, default=100, help="LR linear warmup steps")
    parser.add_argument("--warmdown-ratio", type=float, default=0.5, help="fraction of iterations for LR linear warmdown")
    parser.add_argument("--final-lr-frac", type=float, default=0.05, help="final LR as fraction of peak LR")
    parser.add_argument("--resume-from-step", type=int, default=-1, help="resume training from checkpoint step (-1 = disable)")

    # Planning evaluation (replaces nanochat CORE / val_bpb eval)
    parser.add_argument("--eval-every", type=int, default=250, help="run planning evaluation every N steps (-1 = disable)")
    parser.add_argument("--eval-val-batches", type=int, default=4, help="validation batches for teacher-forced diagnostics")
    parser.add_argument("--eval-val-plan-samples", type=int, default=4, help="held-out validation sequences to plan on")
    parser.add_argument("--plan-context-words", type=int, default=8, help="context length in word latents for val planning")
    parser.add_argument("--plan-horizon", type=int, default=4, help="number of future word steps to plan")
    parser.add_argument("--plan-goal-words", type=int, default=1, help="number of final word latents matched to goal in val planning")
    parser.add_argument("--plan-restarts", type=int, default=4, help="parallel candidate action sequences per plan")
    parser.add_argument("--plan-steps", type=int, default=80, help="Adam optimization steps per plan")
    parser.add_argument("--plan-lr", type=float, default=0.05, help="Adam learning rate for latent action planning")
    parser.add_argument("--plan-prior-weight", type=float, default=1e-3, help="Gaussian prior regularization weight during planning")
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

    # -------------------------------------------------------------------------
    # Build WorldModelConfig (ensuring main Transformer carries bulk of params)
    strides = parse_strides(args.encoder_strides)
    base_dim = args.depth * args.aspect_ratio
    head_dim = min(args.head_dim, base_dim) if base_dim >= 64 else 64
    model_dim = ((base_dim + head_dim - 1) // head_dim) * head_dim
    num_heads = model_dim // head_dim

    # Encoder widens progressively from enc_base_dim -> ... -> n_embd (Transformer width).
    # Decoder mirrors n_embd -> ... -> enc_base_dim -> bytes.
    latent_dim = None if args.latent_dim <= 0 else args.latent_dim
    enc_base_dim = None if args.enc_base_dim <= 0 else args.enc_base_dim
    idm_hidden = None if args.idm_hidden <= 0 else args.idm_hidden
    recon_trunk_scale = 0.0 if args.detach_decoder else args.recon_trunk_scale

    config = WorldModelConfig(
        encoder_strides=strides,
        max_word_len=args.max_word_len,
        latent_dim=latent_dim,
        action_dim=args.action_dim,
        enc_base_dim=enc_base_dim,
        idm_hidden=idm_hidden,
        n_layer=args.depth,
        n_head=num_heads,
        n_kv_head=num_heads,
        n_embd=model_dim,
        window_pattern=args.window_pattern,
        pred_weight=args.pred_weight,
        use_sigreg=not args.no_sigreg,
        sigreg_weight=0.0 if args.no_sigreg else args.sigreg_weight,
        sigreg_num_slices=args.sigreg_slices,
        sigreg_num_knots=args.sigreg_knots,
        sigreg_t_max=args.sigreg_tmax,
        sigreg_group_size=args.sigreg_group_size,
        sigreg_slice_chunk=args.sigreg_slice_chunk,
        kl_weight=args.kl_weight,
        kl_free_bits=args.kl_free_bits,
        recon_weight=args.recon_weight,
        enc_recon_weight=args.enc_recon_weight,
        recon_trunk_scale=recon_trunk_scale,
    )

    config_dict = asdict(config)
    config_dict["encoder_strides"] = list(config.encoder_strides)
    config_dict["encoder_channels"] = list(config.encoder_channels)
    print0(f"WorldModelConfig:\n{json.dumps(config_dict, indent=2)}")
    print0(
        f"Encoder channel pyramid: {' -> '.join(str(c) for c in config.encoder_channels)} "
        f"(latent_dim={config.latent_dim}, transformer n_embd={config.n_embd})"
    )
    print0(f"Total encoder stride: {config.total_stride} bytes/word | Byte seq len: {config.max_byte_len} bytes -> {config.max_word_len} words")

    # Meta-device init pattern from nanochat
    with torch.device("meta"):
        model = ByteWorldModel(config)
    model.to_empty(device=device)
    model.init_weights()

    # Report parameter breakdown
    pcounts = model.num_scaling_params()
    tf_pct = 100.0 * pcounts["transformer_total"] / pcounts["total"]
    print0("Parameter counts:")
    for k, v in pcounts.items():
        pct = 100.0 * v / pcounts["total"]
        print0(f"  {k:24s}: {v:12,} ({pct:5.1f}%)")
    print0(f"Main Transformer carries {tf_pct:.1f}% of all parameters.")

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

    orig_model = model
    should_compile = (args.compile or (device_type == "cuda" and not args.no_compile)) and not args.no_compile
    if should_compile:
        print0("Compiling model with torch.compile(dynamic=False)...")
        model = torch.compile(model, dynamic=False)

    # -------------------------------------------------------------------------
    # Optimizer & GradScaler
    optimizer = orig_model.setup_optimizer(
        matrix_lr=args.matrix_lr,
        conv_lr=args.conv_lr,
        head_lr=args.head_lr,
        scalar_lr=args.scalar_lr,
        weight_decay=args.weight_decay,
    )
    if resuming:
        optimizer.load_state_dict(optimizer_data)
        del optimizer_data

    scaler = torch.amp.GradScaler() if COMPUTE_DTYPE == torch.float16 else None

    # -------------------------------------------------------------------------
    # Byte DataLoaders (ClimbMix parquet shards or offline synthetic fallback)
    L_bytes = config.max_byte_len
    dataloader_resume_state_dict = None if not resuming else meta_data.get("dataloader_state_dict")
    if args.synthetic_data:
        print0("Using synthetic offline byte corpus (--synthetic-data).")
        train_loader = synthetic_byte_data_loader(args.device_batch_size, L_bytes, stride=config.total_stride, device=device)
        build_val_loader = lambda: (b for b, _ in synthetic_byte_data_loader(args.device_batch_size, L_bytes, stride=config.total_stride, device=device))
    else:
        train_loader = byte_distributed_data_loader_with_state_bos_bestfit(
            args.device_batch_size, L_bytes, split="train", stride=config.total_stride,
            device=device, resume_state_dict=dataloader_resume_state_dict, data_dir=args.data_dir,
        )
        build_val_loader = lambda: byte_distributed_data_loader_bos_bestfit(
            args.device_batch_size, L_bytes, split="val", stride=config.total_stride,
            device=device, data_dir=args.data_dir,
        )

    byte_batch, dataloader_state_dict = next(train_loader)

    # Batch size & gradient accumulation (measured in word-level steps)
    words_per_fwdbwd = args.device_batch_size * config.max_word_len
    world_words_per_fwdbwd = words_per_fwdbwd * ddp_world_size
    if args.total_batch_size < world_words_per_fwdbwd:
        total_batch_size = world_words_per_fwdbwd
        print0(f"Adjusted total_batch_size up to minimum micro-batch size: {total_batch_size:,} words")
    else:
        assert args.total_batch_size % world_words_per_fwdbwd == 0, (
            f"total_batch_size ({args.total_batch_size}) must be a multiple of "
            f"device_batch_size * max_word_len * world_size ({world_words_per_fwdbwd})"
        )
        total_batch_size = args.total_batch_size
    grad_accum_steps = total_batch_size // world_words_per_fwdbwd
    print0(
        f"Words / micro-batch: {world_words_per_fwdbwd:,} ({world_words_per_fwdbwd * config.total_stride:,} bytes) | "
        f"Total batch: {total_batch_size:,} words => grad_accum_steps={grad_accum_steps}"
    )

    num_iterations = args.num_iterations
    flops_per_word = orig_model.estimate_flops_per_word()
    plan_prompts = parse_plan_prompts(args.plan_prompt, args.plan_horizon)

    # Schedules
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
        return args.weight_decay * 0.5 * (1.0 + math.cos(math.pi * it / max(num_iterations, 1)))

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

    # -------------------------------------------------------------------------
    # Main Training Loop
    while True:
        last_step = step == num_iterations
        flops_so_far = flops_per_word * total_batch_size * step

        # Planning evaluation (replaces nanochat CORE / val_bpb eval)
        if args.eval_every > 0 and (last_step or step % args.eval_every == 0):
            if master_process:
                print0(f"\n--- Planning Evaluation @ step {step:05d} ---")
                val_loader = build_val_loader()
                eval_out = evaluate_planning(
                    orig_model,
                    val_loader=val_loader,
                    prompts=plan_prompts,
                    val_batches=args.eval_val_batches,
                    val_plan_samples=args.eval_val_plan_samples,
                    plan_context_words=args.plan_context_words,
                    plan_horizon=args.plan_horizon,
                    plan_goal_words=args.plan_goal_words,
                    plan_restarts=args.plan_restarts,
                    plan_steps=args.plan_steps,
                    plan_lr=args.plan_lr,
                    plan_prior_weight=args.plan_prior_weight,
                    verbose=True,
                )
                em = eval_out["metrics"]
                last_plan_mse = em.get("plan/prompt_final_goal_mse", em.get("val/plan_final_goal_mse"))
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
        accum_metrics = None

        for _ in range(grad_accum_steps):
            loss, m = model(byte_batch, kl_weight=kl_w, sample_action=True)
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

            byte_batch, dataloader_state_dict = next(train_loader)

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
            words_per_sec = int(total_batch_size / max(dt, 1e-6))
            bytes_per_sec = words_per_sec * config.total_stride
            mfu = 100.0 * (flops_per_word * total_batch_size / max(dt, 1e-6)) / (gpu_peak_flops * ddp_world_size)
            print0(
                f"step {step:05d}/{num_iterations:05d} | "
                f"tot={accum_metrics['total_loss']:.4f} | "
                f"mse={accum_metrics['pred_mse']:.4f} | "
                f"sigreg={accum_metrics['sigreg']:.4f} | "
                f"kl={accum_metrics['kl_raw']:.3f} | "
                f"recon={accum_metrics['recon_ce']:.4f} (enc={accum_metrics['enc_recon_ce']:.4f}, bpb={accum_metrics['recon_bpb']:.3f}) | "
                f"z_bt_std={accum_metrics['z_bt_std']:.3f} | "
                f"dt={dt * 1000:.1f}ms | bytes/s={bytes_per_sec:,} | mfu={mfu:.1f}%"
            )
            wandb_run.log({
                "step": step,
                "total_training_flops": flops_so_far,
                "train/lrm": lrm,
                "train/kl_weight": kl_w,
                "train/dt": dt,
                "train/words_per_sec": words_per_sec,
                "train/bytes_per_sec": bytes_per_sec,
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
