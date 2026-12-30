"""
Latent-action planning evaluation for the Continuous Latent-Space World Model (LLWM).

Every `--eval-every` steps (default 500):
1. Evaluates teacher-forced validation diagnostics (pred_mse, sigreg, kl_raw,
   ce_loss, pred_cos, decode_acc).
2. Runs held-out validation-sequence goal planning: encodes a validation token
   sequence via CausalTextEncoder, prefills the main causal Transformer, optimizes
   a sequence of latent actions via MSE to reach the goal latent(s), and decodes
   the planned latents back into BPE tokens via CausalTextDecoder.
3. Runs text prompt -> goal token planning (e.g., "." or " Paris") end-to-end
   using Nanochat's BPE tokenizer, CausalTextEncoder, and differentiable
   CausalTextDecoder cross-entropy against the target goal token(s).
"""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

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
    init_goal_ce: float
    final_goal_ce: float
    ce_reduction_pct: float
    goal_hit: bool
    action_norm: float
    decoded_full: str
    decoded_prompt: str
    decoded_plan: str


def prefill_context_cache(
    model,
    z_ctx: torch.Tensor,
    return_pred: bool = False,
):
    """
    Prefill the main Transformer functional cache on context latents z_ctx[:, :-1]
    using deterministic mean actions from the ActionEncoder.

    Args:
        model: LatentWorldModel (uncompiled).
        z_ctx: Tensor of shape (B, T_ctx, latent_dim).
        return_pred: If True, returns (z_pred_ctx, cache); otherwise returns cache.
    Returns:
        RolloutCache (kv + prev_x), or None if T_ctx <= 1 (or tuple with z_pred_ctx).
    """
    T_ctx = z_ctx.size(1)
    if T_ctx <= 1:
        return (None, None) if return_pred else None
    a_ctx = model.action_encoder.encode_mean(z_ctx[:, :-1], z_ctx[:, 1:])
    z_pred_ctx, cache = model.predictor(z_ctx[:, :-1], a_ctx, cache=None, use_cache=True)
    if return_pred:
        return z_pred_ctx, cache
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
    z_last: torch.Tensor,
    planned_actions: torch.Tensor,
    cache: Optional[RolloutCache] = None,
    return_cache: bool = False,
):
    """
    Differentiable autoregressive latent-space rollout through the main Transformer.

    Args:
        model: LatentWorldModel.
        z_last: Last context latent of shape (B, 1, latent_dim).
        planned_actions: Action sequence to execute of shape (B, H, action_dim).
        cache: Prefilled functional RolloutCache for context positions 0..T_ctx-2.
        return_cache: If True, returns (z_traj, cur_cache).

    Returns:
        z_traj: Predicted future latents of shape (B, H, latent_dim) (or tuple with cache).
    """
    H = planned_actions.size(1)
    z_cur = z_last.to(COMPUTE_DTYPE)
    cur_cache = cache
    preds = []
    for h in range(H):
        a_cur = planned_actions[:, h:h + 1].to(COMPUTE_DTYPE)
        z_next, cur_cache = model.predictor(z_cur, a_cur, cache=cur_cache, use_cache=True)
        preds.append(z_next)
        z_cur = z_next
    z_traj = torch.cat(preds, dim=1)
    if return_cache:
        return z_traj, cur_cache
    return z_traj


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
    prior_weight: float = 5e-3,
    seed: int = 42,
) -> dict:
    """
    Gradient-based latent action planning with parallel restarts.

    Optimizes a sequence of latent actions (a_0, ..., a_{H-1}) by unrolling the
    main world-model Transformer autoregressively in continuous latent space and
    minimizing MSE between the final G predicted latents and z_goal (+ Gaussian prior).

    Args:
        model: LatentWorldModel (uncompiled).
        z_ctx: Context latents from CausalTextEncoder (1, T_ctx, D_z).
        z_goal: Target goal latent(s) from CausalTextEncoder (1, G, D_z).
        horizon: Number of future latent steps H to plan (clamped to >= G).
        num_restarts: Number of parallel candidate plans K optimized jointly.
        plan_steps: Number of Adam optimization steps on planned actions.
        plan_lr: Initial Adam learning rate for action optimization.
        prior_weight: L2 Gaussian prior weight 0.5 * ||a||^2 matching N(0, I) KL prior.

    Returns:
        dict with best_z_traj (1, H, D_z), z_pred_ctx (1, T_ctx-1, D_z) or None,
        best_actions (1, H, D_a), and MSE diagnostics.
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
            z_pred_ctx, base_cache_raw = prefill_context_cache(model, z_ctx_det, return_pred=True)
            z_pred_ctx_det = None if z_pred_ctx is None else z_pred_ctx.detach()
            base_cache = detach_cache(base_cache_raw)
            cache_expanded = expand_cache(base_cache, K)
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
            z_traj = rollout_world_model(model, z_last_expanded, actions, cache=cache_expanded)
            goal_err = (z_traj[:, -G:, :].float() - z_goal_expanded).square().mean(dim=(1, 2))  # (K,)
            if step_idx == 0:
                init_goal_mse = float(goal_err.min().item())
            # Sum over action_dim so prior_weight matches training N(0, I) KL scale
            prior_pen = 0.5 * actions.square().sum(dim=-1).mean(dim=1)  # (K,)
            loss = (goal_err + prior_weight * prior_pen).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([actions], max_norm=5.0)
            opt.step()
            scheduler.step()

        with torch.no_grad():
            z_traj_final = rollout_world_model(model, z_last_expanded, actions, cache=cache_expanded)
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
        "z_pred_ctx": z_pred_ctx_det,
        "best_actions": best_actions,
        "init_goal_mse": init_goal_mse,
        "final_goal_mse": final_goal_mse,
        "mse_reduction_pct": reduction,
        "action_norm": action_norm,
    }


def plan_token_goal_actions(
    model,
    z_ctx: torch.Tensor,
    goal_ids: torch.Tensor,
    horizon: int = 4,
    num_restarts: int = 4,
    plan_steps: int = 80,
    plan_lr: float = 0.05,
    prior_weight: float = 5e-3,
    fluency_weight: float = 0.3,
    faithfulness_weight: float = 1.0,
    goal_ce_margin: float = 0.20,
    zero_goal_actions: bool = False,
    soft_goal: bool = False,
    seed: int = 42,
    prompt_ids: Optional[torch.Tensor] = None,
) -> dict:
    """
    Gradient-based latent action planning toward discrete goal token(s) via
    differentiable CausalTextDecoder cross-entropy.

    Unlike encoding `goal_ids` in isolation (which is out-of-distribution for a
    causal RoPE encoder), this rolls out the world model from the prefilled
    context cache, concatenates the detached context predictor latents
    `z_pred_ctx` with the differentiable future trajectory `z_traj`, and
    minimizes cross-entropy on the final G decoded token positions (+ N(0, I)
    action prior). Only the H future actions are optimized; prompt actions are
    fixed to the deterministic ActionEncoder mean.

    Args:
        model: LatentWorldModel (uncompiled).
        z_ctx: Context latents from CausalTextEncoder (1, T_ctx, D_z).
        goal_ids: Target goal token IDs (1, G) of dtype torch.long.
        horizon: Number of future latent steps H to plan (clamped to >= G).
        num_restarts: Number of parallel candidate plans K optimized jointly.
        plan_steps: Number of Adam optimization steps on planned actions.
        plan_lr: Initial Adam learning rate for action optimization.
        prior_weight: L2 Gaussian prior weight 0.5 * ||a||^2 matching N(0, I) KL prior.

    Returns:
        dict with best_z_traj (1, H, D_z), z_pred_ctx (1, T_ctx-1, D_z) or None,
        best_actions (1, H, D_a), best_pred_ids (T_dec,), and CE diagnostics.
    """
    device = z_ctx.device
    G = goal_ids.size(1)
    H = max(int(horizon), G)
    K = max(1, int(num_restarts))
    action_dim = model.config.action_dim

    was_training = model.training
    model.eval()
    prev_req = _freeze_model_params(model)

    try:
        with torch.no_grad():
            z_ctx_det = z_ctx.detach()
            z_ctx_expanded = z_ctx_det.expand(K, -1, -1)
            prompt_ids_expanded = (
                None
                if prompt_ids is None
                else prompt_ids.detach().to(device=device, dtype=torch.long).expand(K, -1)
            )
            goal_ids_det = goal_ids.detach().to(device=device, dtype=torch.long)  # (1, G)
            z_pred_ctx, base_cache_raw = prefill_context_cache(model, z_ctx_det, return_pred=True)
            z_pred_ctx_det = None if z_pred_ctx is None else z_pred_ctx.detach()
            z_pred_ctx_expanded = None if z_pred_ctx_det is None else z_pred_ctx_det.expand(K, -1, -1)
            base_cache = detach_cache(base_cache_raw)
            cache_expanded = expand_cache(base_cache, K)
            z_last_expanded = z_ctx_det[:, -1:, :].expand(K, -1, -1).contiguous()
            goal_targets = goal_ids_det.expand(K, -1).reshape(K * G)

        T_ctx = z_ctx_det.size(1)

        # ------------------------------------------------------------------
        # Soft-Embedding Re-Encoded True a=0 Goal Planning (zero STE, zero hinge, zero steganography)
        # ------------------------------------------------------------------
        if soft_goal and H > G and prompt_ids_expanded is not None:
            n_bridge = H - G
            V = model.config.vocab_size
            with torch.no_grad():
                wte_w = model.encoder.wte.weight[:V].detach().to(COMPUTE_DTYPE)  # (V, enc_D)
                emb_prompt = model.encoder.wte(prompt_ids_expanded).detach().to(COMPUTE_DTYPE)  # (K, T_ctx, enc_D)
                goal_ids_exp = goal_ids_det.expand(K, -1)
                emb_goal_prefix = (
                    model.encoder.wte(goal_ids_exp[:, :-1]).detach().to(COMPUTE_DTYPE)
                    if G > 1
                    else None
                )
                a_zero_full = torch.zeros((K, T_ctx + H - 1, action_dim), device=device, dtype=COMPUTE_DTYPE)
                ctx_pred_ids = (
                    model.decode(z_pred_ctx_expanded).argmax(dim=-1)
                    if z_pred_ctx_expanded is not None
                    else None
                )

            gen = torch.Generator(device=device)
            gen.manual_seed(seed)
            init_a = torch.randn((K, n_bridge, action_dim), generator=gen, device=device, dtype=torch.float32) * 0.25
            init_a[0].zero_()
            actions = nn.Parameter(init_a)

            opt = torch.optim.Adam([actions], lr=plan_lr)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(plan_steps, 1), eta_min=plan_lr * 0.1)

            init_goal_ce = None
            for step_idx in range(plan_steps):
                opt.zero_grad(set_to_none=True)
                # Smoothly anneal soft-embedding temperature 1.0 -> 0.3 (analytic grads, no STE)
                frac = step_idx / max(plan_steps - 1, 1)
                tau = 1.0 - 0.7 * frac

                z_bridge = rollout_world_model(model, z_last_expanded, actions, cache=cache_expanded)
                z_b_dec = (
                    torch.cat([z_pred_ctx_expanded, z_bridge], dim=1)
                    if z_pred_ctx_expanded is not None
                    else z_bridge
                )
                bridge_logits = model.decode(z_b_dec)[:, -n_bridge:, :]  # (K, n_bridge, V) fp32
                p_a_soft = F.softmax(bridge_logits / tau, dim=-1)  # (K, n_bridge, V)
                emb_bridge = p_a_soft.to(wte_w.dtype) @ wte_w  # (K, n_bridge, enc_D)

                emb_all = (
                    torch.cat([emb_prompt, emb_bridge, emb_goal_prefix], dim=1)
                    if emb_goal_prefix is not None
                    else torch.cat([emb_prompt, emb_bridge], dim=1)
                )
                z_re = model.encoder(inputs_embeds=emb_all)
                z_pred_0 = model.predictor(z_re, a_zero_full, cache=None, use_cache=False)
                logits_0 = model.decoder(z_pred_0)  # (K, T_ctx + H - 1, V) fp32

                # 1) Un-hinged soft re-encoded a=0 goal CE (~ true_goal_CE as tau -> 0.3)
                goal_ce = F.cross_entropy(
                    logits_0[:, -G:, :].reshape(K * G, -1),
                    goal_targets,
                    reduction="none",
                ).view(K, G).mean(dim=1)  # (K,)
                if step_idx == 0:
                    init_goal_ce = float(goal_ce.min().item())

                # 2) Action prior + CFG self-prior bridging fluency H(p_a, sg(p_0))
                prior_pen = 0.5 * actions.square().sum(dim=-1).mean(dim=1)
                loss_k = goal_ce + prior_weight * prior_pen
                if fluency_weight > 0.0:
                    bridge_prior_logp = F.log_softmax(
                        logits_0[:, T_ctx - 1:T_ctx - 1 + n_bridge, :].detach(), dim=-1
                    )
                    bridge_p = F.softmax(bridge_logits, dim=-1)
                    fluency_ce = -(bridge_p * bridge_prior_logp).sum(dim=-1).mean(dim=1)
                    loss_k = loss_k + fluency_weight * fluency_ce

                loss_k.sum().backward()
                torch.nn.utils.clip_grad_norm_([actions], max_norm=5.0)
                opt.step()
                scheduler.step()

            # Evaluate EXACT discrete re-encoded a=0 goal CE for final selection & metrics
            with torch.no_grad():
                z_bridge_final = rollout_world_model(model, z_last_expanded, actions, cache=cache_expanded)
                z_b_dec_final = (
                    torch.cat([z_pred_ctx_expanded, z_bridge_final], dim=1)
                    if z_pred_ctx_expanded is not None
                    else z_bridge_final
                )
                bridge_logits_final = model.decode(z_b_dec_final)[:, -n_bridge:, :]
                bridge_ids_final = bridge_logits_final.argmax(dim=-1)  # (K, n_bridge)
                full_ids_0 = (
                    torch.cat([prompt_ids_expanded, bridge_ids_final, goal_ids_exp[:, :-1]], dim=1)
                    if G > 1
                    else torch.cat([prompt_ids_expanded, bridge_ids_final], dim=1)
                )
                z_re_final = model.encoder(full_ids_0)
                z_pred_0_final = model.predictor(z_re_final, a_zero_full, cache=None, use_cache=False)
                logits_0_final = model.decoder(z_pred_0_final)  # (K, T_ctx + H - 1, V)

                final_ces = F.cross_entropy(
                    logits_0_final[:, -G:, :].reshape(K * G, -1),
                    goal_targets,
                    reduction="none",
                ).view(K, G).mean(dim=1)
                final_prior = 0.5 * actions.square().sum(dim=-1).mean(dim=1)
                final_bridge_ce = F.cross_entropy(
                    logits_0_final[:, T_ctx - 1:T_ctx - 1 + n_bridge, :].reshape(K * n_bridge, -1),
                    bridge_ids_final.reshape(K * n_bridge),
                    reduction="none",
                ).view(K, n_bridge).mean(dim=1)
                final_total = final_ces + prior_weight * final_prior + fluency_weight * final_bridge_ce

                goal_pred_ids = logits_0_final[:, -G:, :].argmax(dim=-1)  # (K, G)
                hits = (goal_pred_ids == goal_ids_det).all(dim=1)
                if hits.any():
                    masked_total = torch.where(hits, final_total, torch.full_like(final_total, float("inf")))
                    best_idx = int(masked_total.argmin().item())
                else:
                    best_idx = int(final_total.argmin().item())

                final_goal_ce = float(final_ces[best_idx].item())
                if init_goal_ce is None:
                    init_goal_ce = final_goal_ce
                best_act_opt = actions.detach()[best_idx:best_idx + 1]
                best_actions = torch.cat(
                    [best_act_opt, torch.zeros((1, G, action_dim), device=device, dtype=best_act_opt.dtype)],
                    dim=1,
                )
                best_z_traj = torch.cat(
                    [z_bridge_final[best_idx:best_idx + 1], z_pred_0_final[best_idx:best_idx + 1, -G:, :]],
                    dim=1,
                ).detach()
                tail_ids_best = torch.cat([bridge_ids_final[best_idx], goal_pred_ids[best_idx]], dim=0)
                best_pred_ids = (
                    torch.cat([ctx_pred_ids[best_idx], tail_ids_best], dim=0).detach()
                    if ctx_pred_ids is not None
                    else tail_ids_best.detach()
                )
                goal_hit = bool(hits[best_idx].item())
                action_norm = float(best_act_opt.norm(dim=-1).mean().item())

            reduction = 100.0 * (init_goal_ce - final_goal_ce) / max(init_goal_ce, 1e-8)
            return {
                "best_z_traj": best_z_traj,
                "z_pred_ctx": z_pred_ctx_det,
                "best_actions": best_actions,
                "best_pred_ids": best_pred_ids,
                "init_goal_ce": init_goal_ce,
                "final_goal_ce": final_goal_ce,
                "ce_reduction_pct": reduction,
                "goal_hit": goal_hit,
                "action_norm": action_norm,
            }

        def _compute_reg_pen(z_traj_cur: torch.Tensor, logits_cur: torch.Tensor) -> torch.Tensor:
            """
            Simplified Option-A bridging regularization (zero ad-hoc sub-terms):
              - fluency_weight * H(p_a, p_0): CFG self-prior cross-entropy against the world
                model's own re-encoded a=0 LM distribution p_0(. | x_<=h).
              - faithfulness_weight * MSE(z_bridge, sg(Encoder(decode(z_bridge)))): snaps
                continuous bridging latents onto Encoder's SIGReg manifold (subsumes std=1
                and prevents decoder null-space steganography).
            """
            total_reg = torch.zeros((K,), device=device, dtype=torch.float32)
            if H <= G:
                return total_reg

            need_enc = (prompt_ids_expanded is not None) and (
                fluency_weight > 0.0 or faithfulness_weight > 0.0
            )
            z_prior_in = None
            if need_enc:
                with torch.no_grad():
                    traj_ids = logits_cur[:, -H:-1, :].argmax(dim=-1)  # (K, H - 1)
                    prior_ids = torch.cat([prompt_ids_expanded, traj_ids], dim=1)  # (K, T_ctx + H - 1)
                    z_prior_in = model.encode(prior_ids)

            if fluency_weight > 0.0:
                with torch.no_grad():
                    z_p = (
                        z_prior_in
                        if z_prior_in is not None
                        else torch.cat([z_ctx_expanded, z_traj_cur[:, :-1].detach()], dim=1)
                    )
                    a_zero_all = torch.zeros(
                        (K, z_p.size(1), action_dim),
                        device=device,
                        dtype=z_p.dtype,
                    )
                    z_pred_zero = model.predictor(z_p, a_zero_all, cache=None, use_cache=False)
                    logits_zero = model.decoder(z_pred_zero)  # (K, T_ctx + H - 1, V) fp32
                    bridge_prior_logp = F.log_softmax(logits_zero[:, -H:-G, :], dim=-1)  # (K, H-G, V)

                bridge_p = F.softmax(logits_cur[:, -H:-G, :], dim=-1)  # (K, H-G, V)
                fluency_ce = -(bridge_p * bridge_prior_logp).sum(dim=-1).mean(dim=1)  # H(p_a, p_0)
                total_reg = total_reg + fluency_weight * fluency_ce

            if faithfulness_weight > 0.0 and z_prior_in is not None:
                n_bridge = H - G
                z_enc_bridge = z_prior_in[:, T_ctx:T_ctx + n_bridge].detach().float()
                faith_mse = (z_traj_cur[:, :n_bridge].float() - z_enc_bridge).square().mean(dim=(1, 2))
                total_reg = total_reg + faithfulness_weight * faith_mse

            return total_reg

        use_zero_goal = bool(zero_goal_actions and H > G)
        B_len = (H - G) if use_zero_goal else H
        goal_zero_actions = (
            torch.zeros((K, G, action_dim), device=device, dtype=COMPUTE_DTYPE)
            if use_zero_goal
            else None
        )
        goal_ids_exp = goal_ids_det.expand(K, -1)

        def _forward_rollout(act_param: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            """Roll out candidate actions and decode logits; supports zero_goal_actions causal bridge mode."""
            if not use_zero_goal:
                z_traj_cur = rollout_world_model(model, z_last_expanded, act_param, cache=cache_expanded)
                z_for_dec_cur = (
                    torch.cat([z_pred_ctx_expanded, z_traj_cur], dim=1)
                    if z_pred_ctx_expanded is not None
                    else z_traj_cur
                )
                return z_traj_cur, model.decode(z_for_dec_cur)

            # Causal bridge planning: optimize ONLY bridging actions a_{0..H-G-1},
            # then evaluate the final G goal steps with a_goal = 0 (un-cheat-able goal likelihood!).
            z_bridge, bridge_cache = rollout_world_model(
                model, z_last_expanded, act_param, cache=cache_expanded, return_cache=True
            )
            if G == 1:
                z_goal_chunk = z_bridge[:, -1:]
                z_goal_pred = model.predictor(z_goal_chunk, goal_zero_actions, cache=bridge_cache, use_cache=False)
            elif prompt_ids_expanded is not None:
                # Teacher-force goal prefix latents via Encoder (no open-loop a=0 drift for G>1);
                # gradients flow from ALL G goal logits back through Predictor's KV cache into z_bridge!
                with torch.no_grad():
                    z_b_dec = (
                        torch.cat([z_pred_ctx_expanded, z_bridge.detach()], dim=1)
                        if z_pred_ctx_expanded is not None
                        else z_bridge.detach()
                    )
                    bridge_ids = model.decode(z_b_dec)[:, -B_len:, :].argmax(dim=-1)
                    tf_ids = torch.cat([prompt_ids_expanded, bridge_ids, goal_ids_exp[:, :-1]], dim=1)
                    z_goal_in = model.encode(tf_ids)[:, -(G - 1):, :]
                z_goal_chunk = torch.cat([z_bridge[:, -1:], z_goal_in], dim=1)
                z_goal_pred = model.predictor(z_goal_chunk, goal_zero_actions, cache=bridge_cache, use_cache=False)
            else:
                z_goal_pred = rollout_world_model(model, z_bridge[:, -1:], goal_zero_actions, cache=bridge_cache)

            z_traj_cur = torch.cat([z_bridge, z_goal_pred], dim=1)
            z_for_dec_cur = (
                torch.cat([z_pred_ctx_expanded, z_traj_cur], dim=1)
                if z_pred_ctx_expanded is not None
                else z_traj_cur
            )
            return z_traj_cur, model.decode(z_for_dec_cur)

        # Initialize candidate actions: restart 0 starts at prior mean 0, rest small Gaussian noise
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        init_a = torch.randn((K, B_len, action_dim), generator=gen, device=device, dtype=torch.float32) * 0.25
        init_a[0].zero_()
        actions = nn.Parameter(init_a)

        opt = torch.optim.Adam([actions], lr=plan_lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(plan_steps, 1), eta_min=plan_lr * 0.1)

        init_goal_ce = None
        for step_idx in range(plan_steps):
            opt.zero_grad(set_to_none=True)
            z_traj, logits = _forward_rollout(actions)  # (K, H, D_z), (K, T_dec, V) fp32
            goal_logits = logits[:, -G:, :]  # (K, G, V)
            goal_ce_per_tok = F.cross_entropy(
                goal_logits.reshape(K * G, -1),
                goal_targets,
                reduction="none",
            ).view(K, G)  # (K, G)
            goal_ce = goal_ce_per_tok.mean(dim=1)  # (K,)
            if step_idx == 0:
                init_goal_ce = float(goal_ce.min().item())
            goal_loss = (
                F.relu(goal_ce_per_tok - goal_ce_margin).mean(dim=1)
                if goal_ce_margin > 0.0
                else goal_ce
            )
            # Sum over action_dim so prior_weight matches training N(0, I) KL scale
            prior_pen = 0.5 * actions.square().sum(dim=-1).mean(dim=1)  # (K,)
            reg_pen = _compute_reg_pen(z_traj, logits) if (fluency_weight > 0.0 or faithfulness_weight > 0.0) else torch.zeros_like(goal_ce)
            loss = (goal_loss + prior_weight * prior_pen + reg_pen).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([actions], max_norm=5.0)
            opt.step()
            scheduler.step()

        with torch.no_grad():
            z_traj_final, logits_final = _forward_rollout(actions)
            goal_logits_final = logits_final[:, -G:, :]
            final_ces_per_tok = F.cross_entropy(
                goal_logits_final.reshape(K * G, -1),
                goal_targets,
                reduction="none",
            ).view(K, G)  # (K, G)
            final_ces = final_ces_per_tok.mean(dim=1)  # (K,)
            final_goal_loss = (
                F.relu(final_ces_per_tok - goal_ce_margin).mean(dim=1)
                if goal_ce_margin > 0.0
                else final_ces
            )
            final_prior = 0.5 * actions.square().sum(dim=-1).mean(dim=1)
            final_reg = (
                _compute_reg_pen(z_traj_final, logits_final)
                if (fluency_weight > 0.0 or faithfulness_weight > 0.0)
                else torch.zeros_like(final_ces)
            )
            final_total = final_goal_loss + prior_weight * final_prior + final_reg
            # Prefer restarts that hit the exact goal with lowest total (goal + prior + fluency) loss
            pred_ids_all = logits_final.argmax(dim=-1)  # (K, T_dec)
            hits = (pred_ids_all[:, -G:] == goal_ids_det).all(dim=1)  # (K,)
            if hits.any():
                masked_total = torch.where(hits, final_total, torch.full_like(final_total, float("inf")))
                best_idx = int(masked_total.argmin().item())
            else:
                best_idx = int(final_total.argmin().item())
            final_goal_ce = float(final_ces[best_idx].item())
            if init_goal_ce is None:
                init_goal_ce = final_goal_ce
            best_z_traj = z_traj_final[best_idx:best_idx + 1].detach()
            best_act_opt = actions.detach()[best_idx:best_idx + 1]
            best_actions = (
                torch.cat([best_act_opt, torch.zeros((1, G, action_dim), device=device, dtype=best_act_opt.dtype)], dim=1)
                if use_zero_goal
                else best_act_opt
            )
            best_pred_ids = pred_ids_all[best_idx].detach()
            goal_hit = bool(hits[best_idx].item())
            action_norm = float(best_act_opt.norm(dim=-1).mean().item())
    finally:
        _restore_model_params(model, prev_req)
        if was_training:
            model.train()

    reduction = 100.0 * (init_goal_ce - final_goal_ce) / max(init_goal_ce, 1e-8)
    return {
        "best_z_traj": best_z_traj,
        "z_pred_ctx": z_pred_ctx_det,
        "best_actions": best_actions,
        "best_pred_ids": best_pred_ids,
        "init_goal_ce": init_goal_ce,
        "final_goal_ce": final_goal_ce,
        "ce_reduction_pct": reduction,
        "goal_hit": goal_hit,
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
    fluency_weight: float = 0.3,
    faithfulness_weight: float = 1.0,
    goal_ce_margin: float = 0.20,
    zero_goal_actions: bool = False,
    soft_goal: bool = False,
    seed: int = 42,
) -> PlanResult:
    """
    End-to-end text goal planning:
      tokenize(prompt) -> CausalTextEncoder -> z_ctx
      prefill prompt via ActionEncoder (fixed)
      optimize future latent actions via CausalTextDecoder CE on goal token(s)
      decode [z_pred_ctx, best_z_traj] -> token IDs -> text.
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
        z_ctx = model.encode(prompt_t)   # (1, T_ctx, D_z)

    plan = plan_token_goal_actions(
        model=model,
        z_ctx=z_ctx,
        goal_ids=goal_t,
        horizon=horizon,
        num_restarts=num_restarts,
        plan_steps=plan_steps,
        plan_lr=plan_lr,
        prior_weight=prior_weight,
        fluency_weight=fluency_weight,
        faithfulness_weight=faithfulness_weight,
        goal_ce_margin=goal_ce_margin,
        zero_goal_actions=zero_goal_actions,
        soft_goal=soft_goal,
        seed=seed,
        prompt_ids=prompt_t,
    )

    z_pred_ctx = plan["z_pred_ctx"]
    best_z_traj = plan["best_z_traj"]
    n_ctx_dec = z_pred_ctx.size(1) if z_pred_ctx is not None else 0
    pred_ids = plan["best_pred_ids"].tolist()
    strip_bos = lambda toks: [t for t in toks if t != bos_id]
    decoded_full = tokenizer.decode(strip_bos(pred_ids))
    decoded_prompt = tokenizer.decode(strip_bos(pred_ids[:n_ctx_dec]))
    decoded_plan = tokenizer.decode(strip_bos(pred_ids[n_ctx_dec:]))

    return PlanResult(
        prompt=prompt,
        goal=goal,
        horizon=best_z_traj.size(1),
        init_goal_ce=plan["init_goal_ce"],
        final_goal_ce=plan["final_goal_ce"],
        ce_reduction_pct=plan["ce_reduction_pct"],
        goal_hit=plan["goal_hit"],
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
    1. Teacher-forced validation losses (pred_mse, sigreg, kl_raw, ce_loss, pred_cos, decode_acc).
    2. Held-out validation-sequence goal planning (quantitative latent MSE + decoder comparison).
    3. Text prompt -> goal token(s) planning, decoded via CausalTextDecoder end-to-end.
    """
    was_training = model.training
    model.eval()
    eval_metrics: dict[str, float] = {}
    bos_id = tokenizer.get_bos_token_id()
    strip_bos = lambda toks: [t for t in toks if t != bos_id]

    # 1. Validation teacher-forced losses + in-distribution validation planning
    if val_loader is not None and val_batches > 0:
        acc = {
            "pred_mse": 0.0,
            "sigreg": 0.0,
            "kl_raw": 0.0,
            "ce_loss": 0.0,
            "ce_zero": 0.0,
            "pred_cos": 0.0,
            "decode_acc": 0.0,
            "decode_acc_zero": 0.0,
        }
        saved_val_full = None
        with torch.no_grad():
            for b_idx in range(val_batches):
                batch = next(val_loader)
                if isinstance(batch, tuple) and len(batch) >= 2:
                    vx, vy = batch[0], batch[1]
                    if b_idx == 0:
                        saved_val_full = torch.cat([vx, vy[:, -1:]], dim=1).clone()
                    _, m = model(vx, vy, sample_action=False, compute_decode_metrics=True)
                else:
                    if b_idx == 0:
                        saved_val_full = batch.clone()
                    _, m = model(batch, sample_action=False, compute_decode_metrics=True)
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
                        z_all = model.encode(seq_ids)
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
                            z_pred_ctx = res["z_pred_ctx"]
                            z_for_dec = (
                                torch.cat([z_pred_ctx, res["best_z_traj"]], dim=1)
                                if z_pred_ctx is not None
                                else res["best_z_traj"]
                            )
                            dec_ids = model.decode_ids(z_for_dec)[0].tolist()
                        gt_toks = seq_ids[0, 1:].tolist() if z_pred_ctx is not None else seq_ids[0, T_ctx:].tolist()
                        sample_preview = (
                            tokenizer.decode(strip_bos(gt_toks)),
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

    # 2. Text prompt -> goal token(s) planning (via differentiable decoder CE)
    prompt_list = DEFAULT_PLAN_PROMPTS if prompts is None else prompts
    prompt_results: list[PlanResult] = []
    if prompt_list:
        p_init, p_final, p_red, p_hits = [], [], [], []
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
            p_init.append(res.init_goal_ce)
            p_final.append(res.final_goal_ce)
            p_red.append(res.ce_reduction_pct)
            p_hits.append(1.0 if res.goal_hit else 0.0)
            if verbose:
                print0(
                    f"  [Prompt Plan] prompt={res.prompt!r} -> goal={res.goal!r} (H={res.horizon}) | "
                    f"ce: {res.init_goal_ce:.4f} -> {res.final_goal_ce:.4f} ({res.ce_reduction_pct:+.1f}%) | "
                    f"hit={res.goal_hit}"
                )
                print0(
                    f"    PLANNED: {res.prompt + res.decoded_plan!r}  "
                    f"(plan tail: {res.decoded_plan!r} | ctx recon: {res.decoded_prompt!r})"
                )

        eval_metrics["plan/prompt_init_goal_ce"] = sum(p_init) / len(p_init)
        eval_metrics["plan/prompt_final_goal_ce"] = sum(p_final) / len(p_final)
        eval_metrics["plan/prompt_ce_reduction_pct"] = sum(p_red) / len(p_red)
        eval_metrics["plan/prompt_goal_hit_rate"] = sum(p_hits) / len(p_hits)

    if was_training:
        model.train()

    return {"metrics": eval_metrics, "prompt_results": prompt_results}
