"""
Latent-action planning evaluation for the Large Embedding World Model (LLWM).

Every `--eval-every` steps (default 500):
1. Evaluates teacher-forced validation diagnostics (pred_mse, sigreg, kl_raw,
   pred_cos, readout_acc).
2. Runs held-out validation-sequence goal planning: encodes a validation token
   sequence via `wte`, prefills the causal Transformer, optimizes a sequence of
   latent actions via MSE to reach the goal token embedding(s), and reads out
   predicted embeddings back into BPE tokens via `wte` nearest-neighbor lookup.
3. Runs text prompt -> goal token planning (e.g., "." or " Paris") end-to-end
   using Nanochat's BPE tokenizer and LeT embedding readout.
"""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from nanochat.common import COMPUTE_DTYPE, print0
from nanochat.world_model import RolloutCache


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


def prefill_context_cache(model, e_ctx: torch.Tensor) -> Optional[RolloutCache]:
    """
    Prefill the Transformer functional cache on context token embeddings e_ctx[:, :-1]
    using deterministic mean actions from the ActionEncoder.

    Args:
        model: EmbeddingWorldModel (uncompiled).
        e_ctx: Tensor of shape (B, T_ctx, n_embd).
    Returns:
        RolloutCache (kv + prev_x), or None if T_ctx <= 1.
    """
    T_ctx = e_ctx.size(1)
    if T_ctx <= 1:
        return None
    a_ctx = model.action_encoder.encode_mean(e_ctx[:, :-1], e_ctx[:, 1:])
    _, cache = model.predictor(e_ctx[:, :-1], a_ctx, cache=None, use_cache=True)
    return cache


def detach_cache(cache: Optional[RolloutCache]) -> Optional[RolloutCache]:
    if cache is None:
        return None
    return RolloutCache(
        kv=[(k.detach(), v.detach()) for (k, v) in cache.kv],
        prev_x=cache.prev_x.detach(),
    )


def expand_cache(cache: Optional[RolloutCache], repeats: int) -> Optional[RolloutCache]:
    """Expand a batch-1 prefilled RolloutCache to batch size `repeats`."""
    if cache is None:
        return None
    return RolloutCache(
        kv=[
            (k.expand(repeats, -1, -1, -1).contiguous(), v.expand(repeats, -1, -1, -1).contiguous())
            for (k, v) in cache.kv
        ],
        prev_x=cache.prev_x.expand(repeats, -1, -1).contiguous(),
    )


def rollout_world_model(
    model,
    e_last: torch.Tensor,
    planned_actions: torch.Tensor,
    cache: Optional[RolloutCache] = None,
) -> torch.Tensor:
    """
    Differentiable autoregressive embedding-space rollout through the main Transformer.

    Args:
        model: EmbeddingWorldModel.
        e_last: Last context token embedding of shape (B, 1, n_embd).
        planned_actions: Action sequence to execute of shape (B, H, action_dim).
        cache: Prefilled functional RolloutCache for context positions 0..T_ctx-2.

    Returns:
        e_traj: Predicted future token embeddings of shape (B, H, n_embd).
    """
    H = planned_actions.size(1)
    e_cur = e_last.to(COMPUTE_DTYPE)
    cur_cache = cache
    preds = []
    for h in range(H):
        a_cur = planned_actions[:, h:h + 1].to(COMPUTE_DTYPE)
        e_next, cur_cache = model.predictor(e_cur, a_cur, cache=cur_cache, use_cache=True)
        preds.append(e_next)
        e_cur = e_next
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
    e_ctx: torch.Tensor,
    e_goal: torch.Tensor,
    horizon: int = 4,
    num_restarts: int = 4,
    plan_steps: int = 80,
    plan_lr: float = 0.05,
    prior_weight: float = 5e-3,
    seed: int = 42,
) -> dict:
    """
    Gradient-based latent action planning with parallel restarts.

    Optimizes a sequence of latent actions (a_0, ..., a_{H-1}) by unrolling the
    world model autoregressively in embedding space and minimizing MSE between
    the final G predicted token embeddings and e_goal (+ Gaussian action prior).

    Args:
        model: EmbeddingWorldModel (uncompiled).
        e_ctx: Context token embeddings (1, T_ctx, D).
        e_goal: Target goal token embedding(s) (1, G, D).
        horizon: Number of token steps H to plan (clamped to >= G).
        num_restarts: Number of parallel candidate plans K optimized jointly.
        plan_steps: Number of Adam optimization steps on planned actions.
        plan_lr: Initial Adam learning rate for action optimization.
        prior_weight: L2 Gaussian prior weight 0.5 * ||a||^2 matching N(0, I) KL prior.

    Returns:
        dict with best_e_traj (1, H, D), best_actions (1, H, D_a), and MSE diagnostics.
    """
    device = e_ctx.device
    G = e_goal.size(1)
    H = max(int(horizon), G)
    K = max(1, int(num_restarts))
    action_dim = model.config.action_dim

    was_training = model.training
    model.eval()
    prev_req = _freeze_model_params(model)

    try:
        with torch.no_grad():
            e_ctx_det = e_ctx.detach()
            e_goal_det = e_goal.detach().float()  # (1, G, D)
            base_cache = detach_cache(prefill_context_cache(model, e_ctx_det))
            cache_expanded = expand_cache(base_cache, K)
            e_last_expanded = e_ctx_det[:, -1:, :].expand(K, -1, -1).contiguous()
            e_goal_expanded = e_goal_det.expand(K, -1, -1)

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
            e_traj = rollout_world_model(model, e_last_expanded, actions, cache=cache_expanded)
            goal_err = (e_traj[:, -G:, :].float() - e_goal_expanded).square().mean(dim=(1, 2))  # (K,)
            if step_idx == 0:
                init_goal_mse = float(goal_err.min().item())
            prior_pen = 0.5 * actions.square().mean(dim=(1, 2))  # (K,)
            loss = (goal_err + prior_weight * prior_pen).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([actions], max_norm=5.0)
            opt.step()
            scheduler.step()

        with torch.no_grad():
            e_traj_final = rollout_world_model(model, e_last_expanded, actions, cache=cache_expanded)
            final_errs = (e_traj_final[:, -G:, :].float() - e_goal_expanded).square().mean(dim=(1, 2))
            best_idx = int(final_errs.argmin().item())
            final_goal_mse = float(final_errs[best_idx].item())
            if init_goal_mse is None:
                init_goal_mse = final_goal_mse
            best_e_traj = e_traj_final[best_idx:best_idx + 1].detach()
            best_actions = actions.detach()[best_idx:best_idx + 1]
            action_norm = float(best_actions.norm(dim=-1).mean().item())
    finally:
        _restore_model_params(model, prev_req)
        if was_training:
            model.train()

    reduction = 100.0 * (init_goal_mse - final_goal_mse) / max(init_goal_mse, 1e-8)
    return {
        "best_e_traj": best_e_traj,
        "best_actions": best_actions,
        "init_goal_mse": init_goal_mse,
        "final_goal_mse": final_goal_mse,
        "mse_reduction_pct": reduction,
        "action_norm": action_norm,
    }


def plan_text_prompt_to_goal(
    model,
    tokenizer,
    prompt: str,
    goal: str,
    horizon: int = 4,
    num_restarts: int = 4,
    plan_steps: int = 80,
    plan_lr: float = 0.05,
    prior_weight: float = 5e-3,
    seed: int = 42,
) -> PlanResult:
    """
    End-to-end text goal planning:
      tokenize(prompt) -> wte -> plan latent action sequence via MSE to reach wte(goal) -> LeT readout -> text.
    """
    device = model.get_device()
    bos_id = tokenizer.get_bos_token_id()
    prompt_ids = tokenizer.encode(prompt, prepend=bos_id)
    goal_ids = tokenizer.encode(goal)
    assert len(prompt_ids) >= 1, f"Empty tokenized prompt: {prompt!r}"
    assert len(goal_ids) >= 1, f"Empty tokenized goal: {goal!r}"

    prompt_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    goal_t = torch.tensor([goal_ids], dtype=torch.long, device=device)

    with torch.no_grad():
        e_ctx = model.encode(prompt_t)   # (1, T_ctx, D)
        e_goal = model.encode(goal_t)    # (1, G, D)

    plan = plan_latent_actions(
        model=model,
        e_ctx=e_ctx,
        e_goal=e_goal,
        horizon=horizon,
        num_restarts=num_restarts,
        plan_steps=plan_steps,
        plan_lr=plan_lr,
        prior_weight=prior_weight,
        seed=seed,
    )

    with torch.no_grad():
        e_full = torch.cat([e_ctx, plan["best_e_traj"]], dim=1)  # (1, T_ctx + H, D)
        pred_ids = model.readout(e_full)[0].tolist()
        T_ctx = e_ctx.size(1)
        # Strip leading BOS token if present for cleaner human-readable logging
        strip_bos = lambda toks: [t for t in toks if t != bos_id]
        decoded_full = tokenizer.decode(strip_bos(pred_ids))
        decoded_prompt = tokenizer.decode(strip_bos(pred_ids[:T_ctx]))
        decoded_plan = tokenizer.decode(strip_bos(pred_ids[T_ctx:]))

    return PlanResult(
        prompt=prompt,
        goal=goal,
        horizon=plan["best_e_traj"].size(1),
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
    tokenizer,
    val_loader=None,
    prompts: Optional[list[tuple[str, str, int]]] = None,
    val_batches: int = 4,
    val_plan_samples: int = 4,
    plan_context_tokens: int = 16,
    plan_horizon: int = 4,
    plan_goal_tokens: int = 1,
    plan_restarts: int = 4,
    plan_steps: int = 80,
    plan_lr: float = 0.05,
    plan_prior_weight: float = 5e-3,
    verbose: bool = True,
) -> dict:
    """
    Full planning evaluation suite run every `--eval-every` steps (default 500):
    1. Teacher-forced validation losses (pred_mse, sigreg, kl_raw, pred_cos, readout_acc).
    2. Held-out validation-sequence goal planning (quantitative latent MSE + readout comparison).
    3. Text prompt -> goal token(s) planning, read out via `wte` end-to-end.
    """
    was_training = model.training
    model.eval()
    eval_metrics: dict[str, float] = {}
    bos_id = tokenizer.get_bos_token_id()
    strip_bos = lambda toks: [t for t in toks if t != bos_id]

    # 1. Validation teacher-forced losses + in-distribution validation planning
    if val_loader is not None and val_batches > 0:
        acc = {"pred_mse": 0.0, "sigreg": 0.0, "kl_raw": 0.0, "pred_cos": 0.0, "readout_acc": 0.0}
        saved_val_full = None
        with torch.no_grad():
            for b_idx in range(val_batches):
                batch = next(val_loader)
                if isinstance(batch, tuple) and len(batch) >= 2:
                    vx, vy = batch[0], batch[1]
                    if b_idx == 0:
                        saved_val_full = torch.cat([vx, vy[:, -1:]], dim=1).clone()
                    _, m = model(vx, vy, sample_action=False, compute_readout_metrics=True)
                else:
                    if b_idx == 0:
                        saved_val_full = batch.clone()
                    _, m = model(batch, sample_action=False, compute_readout_metrics=True)
                for k in acc:
                    acc[k] += float(m[k].item())
        for k, v in acc.items():
            eval_metrics[f"val/{k}"] = v / val_batches

        # In-distribution validation planning
        if saved_val_full is not None and val_plan_samples > 0:
            B_val, T_val = saved_val_full.shape
            T_ctx = min(plan_context_tokens, max(1, T_val - plan_horizon))
            H = min(plan_horizon, T_val - T_ctx)
            G = min(plan_goal_tokens, H)
            if H >= 1 and T_ctx >= 1:
                n_samp = min(val_plan_samples, B_val)
                init_mses, final_mses, traj_mses, reds = [], [], [], []
                sample_preview = None
                for i in range(n_samp):
                    seq_ids = saved_val_full[i:i + 1, :T_ctx + H]
                    with torch.no_grad():
                        e_all = model.encode(seq_ids)
                    e_ctx = e_all[:, :T_ctx]
                    e_gt = e_all[:, T_ctx:T_ctx + H]
                    e_goal = e_gt[:, -G:]
                    res = plan_latent_actions(
                        model=model,
                        e_ctx=e_ctx,
                        e_goal=e_goal,
                        horizon=H,
                        num_restarts=plan_restarts,
                        plan_steps=plan_steps,
                        plan_lr=plan_lr,
                        prior_weight=plan_prior_weight,
                        seed=100 + i,
                    )
                    traj_mse = float((res["best_e_traj"].float() - e_gt.float()).square().mean().item())
                    init_mses.append(res["init_goal_mse"])
                    final_mses.append(res["final_goal_mse"])
                    traj_mses.append(traj_mse)
                    reds.append(res["mse_reduction_pct"])

                    if i == 0:
                        with torch.no_grad():
                            e_full = torch.cat([e_ctx, res["best_e_traj"]], dim=1)
                            dec_ids = model.readout(e_full)[0].tolist()
                        sample_preview = (
                            tokenizer.decode(strip_bos(seq_ids[0].tolist())),
                            tokenizer.decode(strip_bos(dec_ids)),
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

    # 2. Text prompt -> goal token(s) planning
    prompt_list = DEFAULT_PLAN_PROMPTS if prompts is None else prompts
    prompt_results: list[PlanResult] = []
    if prompt_list:
        p_init, p_final, p_red = [], [], []
        for idx, (prompt_str, goal_str, h_override) in enumerate(prompt_list):
            h_use = h_override if h_override > 0 else plan_horizon
            res = plan_text_prompt_to_goal(
                model=model,
                tokenizer=tokenizer,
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
