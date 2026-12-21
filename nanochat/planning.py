"""
Latent-action planning evaluation for the Byte World Model.

Replaces nanochat's token-level CORE/bpb evaluation with goal-directed planning:
1. Encode a prompt into word-level latents via the causal 1D-Conv encoder.
2. Prefill the main causal Transformer predictor on the prompt context.
3. Encode a goal (e.g., "." or a word-level goal such as " Paris") via the encoder.
4. Optimize a sequence of latent actions (with Gaussian prior regularization and
   parallel restarts) through differentiable autoregressive Transformer rollouts
   to minimize MSE to the goal representation(s).
5. Decode the entire prompt + planned trajectory back into UTF-8 text via the
   fast 1D-Conv decoder.
"""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from nanochat.byte_dataloader import (
    BOS_BYTE,
    align_bytes,
    decode_bytes_to_text,
    encode_text_to_bytes,
)
from nanochat.common import COMPUTE_DTYPE, print0


DEFAULT_PLAN_PROMPTS: list[tuple[str, str, int]] = [
    ("The capital of France is", ".", 4),
    ("The capital of France is", " Paris", 4),
    ("The sun rises in the", ".", 4),
    ("The sun rises in the", " east", 4),
    ("Water freezes at zero", " degrees", 4),
]


@dataclass
class PlanResult:
    prompt: str
    goal: str
    horizon: int
    init_goal_mse: float
    final_goal_mse: float
    mse_reduction_pct: float
    action_norm: float
    decoded_full: str
    decoded_prompt: str
    decoded_plan: str


def prefill_context_kv(model, z_ctx: torch.Tensor):
    """
    Prefill the main Transformer KV cache on context latents z_ctx[:, :-1]
    using deterministic mean actions from the ActionEncoder.

    Args:
        model: ByteWorldModel (uncompiled).
        z_ctx: Tensor of shape (B, T_ctx, latent_dim).
    Returns:
        past_kv: list of (k, v) tuples per layer, or None if T_ctx == 1.
    """
    T_ctx = z_ctx.size(1)
    if T_ctx <= 1:
        return None
    a_ctx = model.action_encoder.encode_mean(z_ctx[:, :-1], z_ctx[:, 1:])
    _, past_kv = model.predictor(z_ctx[:, :-1], a_ctx, past_kv=None, use_cache=True)
    return past_kv


def expand_kv(past_kv, repeats: int):
    """Expand a batch-1 prefilled KV cache to batch size `repeats`."""
    if past_kv is None:
        return None
    return [
        (k.expand(repeats, -1, -1, -1).contiguous(), v.expand(repeats, -1, -1, -1).contiguous())
        for (k, v) in past_kv
    ]


def rollout_world_model(
    model,
    z_last: torch.Tensor,
    planned_actions: torch.Tensor,
    past_kv=None,
) -> torch.Tensor:
    """
    Differentiable autoregressive rollout through the main Transformer predictor.

    Args:
        model: ByteWorldModel.
        z_last: Last context word latent of shape (B, 1, latent_dim).
        planned_actions: Action sequence to execute of shape (B, H, action_dim).
        past_kv: Prefilled functional KV cache for context positions 0..T_ctx-2.

    Returns:
        z_traj: Predicted future word latents of shape (B, H, latent_dim).
    """
    H = planned_actions.size(1)
    z_cur = z_last.to(COMPUTE_DTYPE)
    kv = past_kv
    preds = []
    for h in range(H):
        a_cur = planned_actions[:, h:h + 1].to(COMPUTE_DTYPE)
        z_next, kv = model.predictor(z_cur, a_cur, past_kv=kv, use_cache=True)
        preds.append(z_next)
        z_cur = z_next
    return torch.cat(preds, dim=1)


def _freeze_model_params(model: nn.Module) -> list[bool]:
    prev = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)
    return prev


def _restore_model_params(model: nn.Module, prev: list[bool]) -> None:
    for p, flag in zip(model.parameters(), prev):
        p.requires_grad_(flag)


def plan_latent_actions(
    model,
    z_ctx: torch.Tensor,
    z_goal: torch.Tensor,
    horizon: int = 4,
    num_restarts: int = 4,
    plan_steps: int = 80,
    plan_lr: float = 0.05,
    prior_weight: float = 1e-3,
    seed: int = 42,
) -> dict:
    """
    Gradient-based latent action planning with parallel restarts.

    Args:
        model: ByteWorldModel (uncompiled).
        z_ctx: Context word latents (1, T_ctx, D_z).
        z_goal: Target goal word latent(s) (1, G, D_z).
        horizon: Number of word steps H to plan (clamped to >= G).
        num_restarts: Number of parallel candidate plans K optimized jointly.
        plan_steps: Number of Adam optimization steps on planned actions.
        plan_lr: Initial Adam learning rate for action optimization.
        prior_weight: L2 Gaussian prior weight 0.5 * ||a||^2 matching N(0, I) KL prior.

    Returns:
        dict with best_z_traj (1, H, D_z), best_actions (1, H, D_a), and MSE diagnostics.
    """
    device = z_ctx.device
    G = z_goal.size(1)
    H = max(int(horizon), G)
    K = max(1, int(num_restarts))
    action_dim = model.config.action_dim

    was_training = model.training
    model.eval()
    prev_req = _freeze_model_params(model)

    try:
        with torch.no_grad():
            z_ctx_det = z_ctx.detach()
            z_goal_det = z_goal.detach().float()  # (1, G, D_z)
            base_kv = prefill_context_kv(model, z_ctx_det)
            if base_kv is not None:
                base_kv = [(k.detach(), v.detach()) for (k, v) in base_kv]
            kv_expanded = expand_kv(base_kv, K)
            z_last_expanded = z_ctx_det[:, -1:, :].expand(K, -1, -1).contiguous()
            z_goal_expanded = z_goal_det.expand(K, -1, -1)

        # Initialize candidate actions: restart 0 starts at prior mean 0, rest small Gaussian noise
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        init_a = torch.randn((K, H, action_dim), generator=gen, device=device, dtype=torch.float32) * 0.25
        init_a[0].zero_()
        actions = nn.Parameter(init_a)

        opt = torch.optim.Adam([actions], lr=plan_lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(plan_steps, 1), eta_min=plan_lr * 0.1)

        init_goal_mse = None
        for step_idx in range(plan_steps):
            opt.zero_grad(set_to_none=True)
            z_traj = rollout_world_model(model, z_last_expanded, actions, past_kv=kv_expanded)
            goal_err = (z_traj[:, -G:, :].float() - z_goal_expanded).square().mean(dim=(1, 2))  # (K,)
            if step_idx == 0:
                init_goal_mse = float(goal_err.min().item())
            prior_pen = 0.5 * actions.square().mean(dim=(1, 2))  # (K,)
            loss = (goal_err + prior_weight * prior_pen).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([actions], max_norm=5.0)
            opt.step()
            scheduler.step()

        with torch.no_grad():
            z_traj_final = rollout_world_model(model, z_last_expanded, actions, past_kv=kv_expanded)
            final_errs = (z_traj_final[:, -G:, :].float() - z_goal_expanded).square().mean(dim=(1, 2))
            best_idx = int(final_errs.argmin().item())
            final_goal_mse = float(final_errs[best_idx].item())
            if init_goal_mse is None:
                init_goal_mse = final_goal_mse
            best_z_traj = z_traj_final[best_idx:best_idx + 1].detach()
            best_actions = actions.detach()[best_idx:best_idx + 1]
            action_norm = float(best_actions.norm(dim=-1).mean().item())
    finally:
        _restore_model_params(model, prev_req)
        if was_training:
            model.train()

    reduction = 100.0 * (init_goal_mse - final_goal_mse) / max(init_goal_mse, 1e-8)
    return {
        "best_z_traj": best_z_traj,
        "best_actions": best_actions,
        "init_goal_mse": init_goal_mse,
        "final_goal_mse": final_goal_mse,
        "mse_reduction_pct": reduction,
        "action_norm": action_norm,
    }


def plan_text_prompt_to_goal(
    model,
    prompt: str,
    goal: str,
    horizon: int = 4,
    num_restarts: int = 4,
    plan_steps: int = 80,
    plan_lr: float = 0.05,
    prior_weight: float = 1e-3,
    seed: int = 42,
) -> PlanResult:
    """
    End-to-end text goal planning:
      encode(prompt) -> plan latent word sequence to reach encode(goal) -> decode full sequence.
    """
    device = model.get_device()
    stride = model.config.total_stride

    prompt_bytes = align_bytes(
        encode_text_to_bytes(prompt, prepend_bos=True),
        stride=stride,
        pad_left=True,
        pad_id=BOS_BYTE,
    )
    goal_bytes = align_bytes(
        encode_text_to_bytes(goal, prepend_bos=True),
        stride=stride,
        pad_left=True,
        pad_id=BOS_BYTE,
    )

    prompt_t = torch.tensor([prompt_bytes], dtype=torch.long, device=device)
    goal_t = torch.tensor([goal_bytes], dtype=torch.long, device=device)

    with torch.no_grad():
        z_ctx = model.encode(prompt_t)   # (1, T_ctx, D_z)
        z_goal = model.encode(goal_t)    # (1, G, D_z)

    plan = plan_latent_actions(
        model=model,
        z_ctx=z_ctx,
        z_goal=z_goal,
        horizon=horizon,
        num_restarts=num_restarts,
        plan_steps=plan_steps,
        plan_lr=plan_lr,
        prior_weight=prior_weight,
        seed=seed,
    )

    with torch.no_grad():
        z_full = torch.cat([z_ctx, plan["best_z_traj"]], dim=1)  # (1, T_ctx + H, D_z)
        logits_full = model.decode(z_full)                        # (1, (T_ctx + H) * S, vocab)
        pred_bytes = logits_full.argmax(dim=-1)[0]
        prompt_byte_len = z_ctx.size(1) * stride
        decoded_full = decode_bytes_to_text(pred_bytes)
        decoded_prompt = decode_bytes_to_text(pred_bytes[:prompt_byte_len])
        decoded_plan = decode_bytes_to_text(pred_bytes[prompt_byte_len:])

    return PlanResult(
        prompt=prompt,
        goal=goal,
        horizon=plan["best_z_traj"].size(1),
        init_goal_mse=plan["init_goal_mse"],
        final_goal_mse=plan["final_goal_mse"],
        mse_reduction_pct=plan["mse_reduction_pct"],
        action_norm=plan["action_norm"],
        decoded_full=decoded_full,
        decoded_prompt=decoded_prompt,
        decoded_plan=decoded_plan,
    )


def evaluate_planning(
    model,
    val_loader=None,
    prompts: Optional[list[tuple[str, str, int]]] = None,
    val_batches: int = 4,
    val_plan_samples: int = 4,
    plan_context_words: int = 8,
    plan_horizon: int = 4,
    plan_goal_words: int = 1,
    plan_restarts: int = 4,
    plan_steps: int = 80,
    plan_lr: float = 0.05,
    plan_prior_weight: float = 1e-3,
    verbose: bool = True,
) -> dict:
    """
    Full planning evaluation suite run every `--eval-every` steps:
    1. Teacher-forced validation losses (pred_mse, sigreg, kl_raw, recon_ce, recon_bpb).
    2. Held-out validation-sequence goal planning (quantitative latent MSE + decoded comparison).
    3. Text prompt -> goal planning (e.g., "." and word-level goals), decoded end-to-end.
    """
    was_training = model.training
    model.eval()
    stride = model.config.total_stride
    eval_metrics: dict[str, float] = {}

    # 1. Validation teacher-forced losses + in-distribution validation planning
    if val_loader is not None and val_batches > 0:
        acc = {"pred_mse": 0.0, "sigreg": 0.0, "kl_raw": 0.0, "recon_ce": 0.0, "recon_bpb": 0.0}
        saved_val_batch = None
        with torch.no_grad():
            for b_idx in range(val_batches):
                val_bytes = next(val_loader)
                if b_idx == 0:
                    saved_val_batch = val_bytes.clone()
                _, m = model(val_bytes, sample_action=False)
                for k in acc:
                    acc[k] += float(m[k].item())
        for k, v in acc.items():
            eval_metrics[f"val/{k}"] = v / val_batches

        # In-distribution validation planning
        if saved_val_batch is not None and val_plan_samples > 0:
            B_val, L_val = saved_val_batch.shape
            T_val = L_val // stride
            T_ctx = min(plan_context_words, max(1, T_val - plan_horizon))
            H = min(plan_horizon, T_val - T_ctx)
            G = min(plan_goal_words, H)
            if H >= 1 and T_ctx >= 1:
                n_samp = min(val_plan_samples, B_val)
                init_mses, final_mses, traj_mses, reds = [], [], [], []
                sample_preview = None
                for i in range(n_samp):
                    seq_bytes = saved_val_batch[i:i + 1, :(T_ctx + H) * stride]
                    with torch.no_grad():
                        z_all = model.encode(seq_bytes)
                    z_ctx = z_all[:, :T_ctx]
                    z_gt = z_all[:, T_ctx:T_ctx + H]
                    z_goal = z_gt[:, -G:]
                    res = plan_latent_actions(
                        model=model,
                        z_ctx=z_ctx,
                        z_goal=z_goal,
                        horizon=H,
                        num_restarts=plan_restarts,
                        plan_steps=plan_steps,
                        plan_lr=plan_lr,
                        prior_weight=plan_prior_weight,
                        seed=100 + i,
                    )
                    traj_mse = float((res["best_z_traj"].float() - z_gt.float()).square().mean().item())
                    init_mses.append(res["init_goal_mse"])
                    final_mses.append(res["final_goal_mse"])
                    traj_mses.append(traj_mse)
                    reds.append(res["mse_reduction_pct"])

                    if i == 0:
                        with torch.no_grad():
                            z_full = torch.cat([z_ctx, res["best_z_traj"]], dim=1)
                            dec_bytes = model.decode(z_full).argmax(dim=-1)[0]
                        sample_preview = (
                            decode_bytes_to_text(seq_bytes[0]),
                            decode_bytes_to_text(dec_bytes),
                        )

                eval_metrics["val/plan_init_goal_mse"] = sum(init_mses) / len(init_mses)
                eval_metrics["val/plan_final_goal_mse"] = sum(final_mses) / len(final_mses)
                eval_metrics["val/plan_traj_mse"] = sum(traj_mses) / len(traj_mses)
                eval_metrics["val/plan_mse_reduction_pct"] = sum(reds) / len(reds)
                if verbose and sample_preview is not None:
                    gt_txt, plan_txt = sample_preview
                    print0(
                        f"  [Val Plan] init_mse={eval_metrics['val/plan_init_goal_mse']:.4f} -> "
                        f"final_mse={eval_metrics['val/plan_final_goal_mse']:.4f} "
                        f"({eval_metrics['val/plan_mse_reduction_pct']:+.1f}%) | "
                        f"traj_mse={eval_metrics['val/plan_traj_mse']:.4f}"
                    )
                    print0(f"    GT  : {gt_txt!r}")
                    print0(f"    PLAN: {plan_txt!r}")

    # 2. Text prompt -> goal planning (punctuation "." and word-level goals)
    prompt_list = DEFAULT_PLAN_PROMPTS if prompts is None else prompts
    prompt_results: list[PlanResult] = []
    if prompt_list:
        p_init, p_final, p_red = [], [], []
        for idx, (prompt_str, goal_str, h_override) in enumerate(prompt_list):
            h_use = h_override if h_override > 0 else plan_horizon
            res = plan_text_prompt_to_goal(
                model=model,
                prompt=prompt_str,
                goal=goal_str,
                horizon=h_use,
                num_restarts=plan_restarts,
                plan_steps=plan_steps,
                plan_lr=plan_lr,
                prior_weight=plan_prior_weight,
                seed=42 + idx,
            )
            prompt_results.append(res)
            p_init.append(res.init_goal_mse)
            p_final.append(res.final_goal_mse)
            p_red.append(res.mse_reduction_pct)
            if verbose:
                print0(
                    f"  [Prompt Plan] prompt={res.prompt!r} -> goal={res.goal!r} (H={res.horizon}) | "
                    f"mse: {res.init_goal_mse:.4f} -> {res.final_goal_mse:.4f} ({res.mse_reduction_pct:+.1f}%)"
                )
                print0(f"    DECODED FULL: {res.decoded_full!r}  (plan tail: {res.decoded_plan!r})")

        eval_metrics["plan/prompt_init_goal_mse"] = sum(p_init) / len(p_init)
        eval_metrics["plan/prompt_final_goal_mse"] = sum(p_final) / len(p_final)
        eval_metrics["plan/prompt_mse_reduction_pct"] = sum(p_red) / len(p_red)

    if was_training:
        model.train()

    return {"metrics": eval_metrics, "prompt_results": prompt_results}
