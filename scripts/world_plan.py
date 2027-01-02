"""
Standalone CLI for Latent-Action Planning with a trained LLWM checkpoint.

Supports:
  1. Single-shot planning from any PROMPT toward any GOAL token(s) over horizon H.
  2. Receding-horizon MPC planning: plans H steps ahead, commits the first C planned
     tokens onto the context, re-encodes the updated token sequence through
     CausalTextEncoder, and re-plans iteratively (either fixed lookahead H or
     shrinking horizon H -> H-C -> ...).
  3. Optional comparison against zero-action (a=0) and prior-sampled (a~N(0,I))
     rollouts from the same checkpoint.
  4. Interactive REPL mode (--interactive) to test arbitrary prompts/goals without
     reloading the checkpoint.

Examples:
  # Single-shot planning (auto-loads latest checkpoint in world_checkpoints/world_d10):
  python -m scripts.world_plan --model-tag world_d10 \
      --prompt "The capital of France is" --goal " Paris" --horizon 4

  # Receding-horizon MPC (fixed lookahead H=4, commit 1 token per round for 5 rounds):
  python -m scripts.world_plan --model-tag world_d10 \
      --prompt "Once upon a time there was a" --goal "." \
      --horizon 4 --commit-tokens 1 --receding-rounds 5

  # Shrinking-horizon MPC (total horizon H=8, re-plan every 2 committed tokens):
  python -m scripts.world_plan --model-tag world_d10 \
      --prompt "The capital of France is" --goal "." \
      --horizon 8 --commit-tokens 2 --shrink-horizon

  # Interactive mode (test any prompt/goal/horizon/receding settings):
  python -m scripts.world_plan --model-tag world_d10 --interactive

  # Run full validation + default prompt suite:
  python -m scripts.world_plan --model-tag world_d10 --eval-val
"""

import argparse
import glob
import os
import time
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from nanochat.common import COMPUTE_DTYPE, autodetect_device_type, get_base_dir
from nanochat.planning import (
    DEFAULT_PLAN_PROMPTS,
    evaluate_planning,
    plan_token_goal_actions,
    prefill_context_cache,
    rollout_world_model,
)
from nanochat.world_model import LatentWorldModel, WorldModelConfig
from scripts.world_train import _SyntheticTokenizer, load_world_checkpoint


# -----------------------------------------------------------------------------
# Checkpoint discovery & loading

def resolve_checkpoint(
    checkpoint_path: Optional[str],
    model_tag: str,
    step: int,
) -> tuple[str, int]:
    """Return (checkpoint_dir, step) from either an explicit .pt path or model_tag."""
    if checkpoint_path:
        ckpt_file = os.path.abspath(checkpoint_path)
        assert os.path.isfile(ckpt_file), f"Checkpoint file not found: {ckpt_file}"
        ckpt_dir = os.path.dirname(ckpt_file)
        base = os.path.basename(ckpt_file)
        if step < 0:
            # Expect model_XXXXXX.pt
            stem = os.path.splitext(base)[0]
            step = int(stem.split("_")[-1])
        return ckpt_dir, step

    ckpt_dir = os.path.join(get_base_dir(), "world_checkpoints", model_tag)
    assert os.path.isdir(ckpt_dir), (
        f"Checkpoint directory not found: {ckpt_dir}\n"
        f"Check NANOCHAT_BASE_DIR (currently base_dir={get_base_dir()}) or pass --checkpoint /path/to/model_XXXXXX.pt"
    )
    if step >= 0:
        return ckpt_dir, step

    pt_files = sorted(glob.glob(os.path.join(ckpt_dir, "model_*.pt")))
    assert len(pt_files) > 0, f"No model_*.pt checkpoints found in {ckpt_dir}"
    latest = pt_files[-1]
    latest_step = int(os.path.splitext(os.path.basename(latest))[0].split("_")[-1])
    return ckpt_dir, latest_step


def load_model_and_tokenizer(
    ckpt_dir: str,
    step: int,
    device: torch.device,
    use_synthetic_tokenizer: bool = False,
):
    model_data, _, meta = load_world_checkpoint(ckpt_dir, step, device, load_optimizer=False)
    mc = dict(meta["model_config"])
    # Backwards-compat: legacy checkpoints saved before action_fixed_std used learned logstd_head
    if "action_fixed_std" not in mc:
        mc["action_fixed_std"] = 0.0
    cfg = WorldModelConfig(**mc)

    # Build model on device and initialize non-persistent buffers (RoPE cos/sin, SIGReg quadrature)
    with torch.device("meta"):
        model = LatentWorldModel(cfg)
    model.to_empty(device=device)
    model.init_weights()

    state = {k.removeprefix("_orig_mod."): v for k, v in model_data.items()}
    model.load_state_dict(state, strict=True, assign=True)
    model.eval()

    if use_synthetic_tokenizer:
        tokenizer = _SyntheticTokenizer()
    else:
        from nanochat.tokenizer import get_tokenizer
        tokenizer = get_tokenizer()
        if tokenizer.get_vocab_size() != cfg.vocab_size:
            print(
                f"WARNING: Loaded tokenizer vocab_size={tokenizer.get_vocab_size()} "
                f"differs from checkpoint vocab_size={cfg.vocab_size}."
            )

    return model, tokenizer, meta


# -----------------------------------------------------------------------------
# Baseline rollouts (zero-action & prior-sampled)

@torch.no_grad()
def rollout_baseline(
    model: LatentWorldModel,
    tokenizer,
    prompt_ids: list[int],
    horizon: int,
    prior_std: float = 0.0,
    seed: int = 42,
) -> tuple[list[int], str]:
    """Roll out the world model with zero actions (prior_std=0) or N(0, prior_std^2 I)."""
    device = model.get_device()
    bos_id = tokenizer.get_bos_token_id()
    prompt_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    z_ctx = model.encode(prompt_t)
    z_pred_ctx, cache = prefill_context_cache(model, z_ctx, return_pred=True)

    if prior_std > 0.0:
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        actions = torch.randn((1, horizon, model.config.action_dim), generator=gen, device=device) * prior_std
    else:
        actions = torch.zeros((1, horizon, model.config.action_dim), device=device)

    z_traj = rollout_world_model(model, z_ctx[:, -1:], actions, cache=cache)
    z_for_dec = torch.cat([z_pred_ctx, z_traj], dim=1) if z_pred_ctx is not None else z_traj
    pred_ids = model.decode_ids(z_for_dec)[0].tolist()
    n_ctx_dec = z_pred_ctx.size(1) if z_pred_ctx is not None else 0
    tail_ids = pred_ids[n_ctx_dec:]
    tail_text = tokenizer.decode([t for t in tail_ids if t != bos_id])
    return tail_ids, tail_text


@torch.no_grad()
def rollout_reencoded_zero_baseline(
    model: LatentWorldModel,
    tokenizer,
    prompt_ids: list[int],
    horizon: int,
) -> tuple[list[int], str]:
    """Autoregressive 1-step a=0 baseline with discrete re-encoding at each step."""
    device = model.get_device()
    bos_id = tokenizer.get_bos_token_id()
    ids = list(prompt_ids)
    tail_ids: list[int] = []
    for _ in range(horizon):
        x = torch.tensor([ids], dtype=torch.long, device=device)
        z = model.encode(x)
        a0 = torch.zeros((1, z.size(1), model.config.action_dim), device=device, dtype=z.dtype)
        zp = model.predictor(z, a0)
        nxt = int(model.decoder(zp)[0, -1].argmax().item())
        ids.append(nxt)
        tail_ids.append(nxt)
    tail_text = tokenizer.decode([t for t in tail_ids if t != bos_id])
    return tail_ids, tail_text


@torch.no_grad()
def evaluate_true_zero_ce(
    model: LatentWorldModel,
    prompt_ids: list[int],
    bridge_ids: list[int],
    goal_ids: list[int],
) -> tuple[float, float]:
    """
    Evaluate true re-encoded a=0 cross-entropy on [prompt, bridge, goal]:
      - bridge_ce: unconditional LM surprisal of the planned bridging tokens
      - goal_ce:   unconditional LM surprisal of the goal tokens GIVEN the planned bridge
                   (zero action forcing — measures true causal goal likelihood!)
    """
    device = model.get_device()
    full_ids = prompt_ids + bridge_ids + goal_ids
    x = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([full_ids[1:]], dtype=torch.long, device=device)
    z = model.encode(x)
    a0 = torch.zeros((1, z.size(1), model.config.action_dim), device=device, dtype=z.dtype)
    logits = model.decoder(model.predictor(z, a0))
    ce_all = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="none")
    n_p = len(prompt_ids) - 1  # targets aligned to prompt[1:]
    n_b = len(bridge_ids)
    n_g = len(goal_ids)
    bridge_ce = float(ce_all[n_p:n_p + n_b].mean().item()) if n_b > 0 else 0.0
    goal_ce = float(ce_all[n_p + n_b:n_p + n_b + n_g].mean().item()) if n_g > 0 else 0.0
    return bridge_ce, goal_ce


# -----------------------------------------------------------------------------
# Single-shot and Receding-Horizon (MPC) Planning

@dataclass
class RecedingStepLog:
    round_idx: int
    horizon_used: int
    init_goal_ce: float
    final_goal_ce: float
    ce_reduction_pct: float
    goal_hit_in_plan: bool
    action_norm: float
    planned_tail_text: str
    committed_text: str
    committed_ids: list[int]
    elapsed_ms: float


@dataclass
class RecedingPlanOutput:
    prompt: str
    goal: str
    committed_ids: list[int]
    committed_text: str
    full_text: str
    goal_reached: bool
    steps: list[RecedingStepLog]
    total_ms: float


def _ends_with(seq: list[int], suffix: list[int]) -> bool:
    return len(suffix) > 0 and len(seq) >= len(suffix) and seq[-len(suffix):] == suffix


def _contains_subseq(seq: list[int], subseq: list[int]) -> bool:
    m = len(subseq)
    if m == 0 or len(seq) < m:
        return False
    for i in range(len(seq) - m + 1):
        if seq[i:i + m] == subseq:
            return True
    return False


def run_receding_horizon_plan(
    model: LatentWorldModel,
    tokenizer,
    prompt: str,
    goal: str,
    horizon: int = 4,
    commit_tokens: int = 1,
    receding_rounds: int = 1,
    shrink_horizon: bool = False,
    shrink_ce_threshold: float = 0.0,
    accept_on_hit: bool = False,
    accept_ce_threshold: float = 0.0,
    accept_tail_on_final: bool = True,
    stop_on_goal: bool = True,
    num_restarts: int = 4,
    plan_steps: int = 80,
    plan_lr: float = 0.05,
    prior_weight: float = 0.05,
    seed: int = 42,
    rerank_a0: bool = False,
    rerank_bridge_weight: float = 1.0,
    rerank_goal_weight: float = 1.0,
    verbose: bool = True,
) -> RecedingPlanOutput:
    """
    Receding-horizon MPC planning in LLWM's continuous latent space.

    Modes:
      - Single-shot (receding_rounds=1, shrink_horizon=False):
        Plans `horizon` steps once and accepts all `horizon` planned tokens.
      - Fixed-horizon receding MPC (receding_rounds > 1, shrink_horizon=False):
        Each round plans `horizon` steps ahead toward `goal`, commits the first
        `commit_tokens` planned tokens onto the discrete context, re-encodes the
        updated context via CausalTextEncoder, and re-plans. On the final round
        (if `accept_tail_on_final=True`), accepts the full planned tail.
      - Shrinking-horizon MPC (shrink_horizon=True):
        Starts at `H_cur = horizon`, commits `commit_tokens` per round, and
        decrements `H_cur -= commit_tokens` each round until `H_cur <= max(commit_tokens, G)`
        (or `receding_rounds` is reached if explicitly > 1), so total generated
        tokens equals `horizon` while re-planning closed-loop every `commit_tokens`.
    """
    device = model.get_device()
    bos_id = tokenizer.get_bos_token_id()
    strip_bos = lambda toks: [t for t in toks if t != bos_id]

    context_ids = tokenizer.encode(prompt, prepend=bos_id)
    goal_ids = tokenizer.encode(goal)
    assert len(context_ids) >= 1, f"Empty tokenized prompt: {prompt!r}"
    assert len(goal_ids) >= 1, f"Empty tokenized goal: {goal!r}"

    G = len(goal_ids)
    H_init = max(int(horizon), G)
    C = max(1, int(commit_tokens))
    goal_t = torch.tensor([goal_ids], dtype=torch.long, device=device)

    # Determine round schedule
    adaptive_shrink = shrink_ce_threshold > 0.0
    shrinking_active = bool(shrink_horizon and not adaptive_shrink)
    if adaptive_shrink:
        max_rounds = int(receding_rounds) if receding_rounds > 1 else 12
    elif shrink_horizon:
        # Auto-compute rounds to cover H_init if user left receding_rounds at default 1
        if receding_rounds <= 1:
            max_rounds = max(1, (H_init - G + C - 1) // C + 1)
        else:
            max_rounds = int(receding_rounds)
    else:
        max_rounds = max(1, int(receding_rounds))

    committed_ids: list[int] = []
    step_logs: list[RecedingStepLog] = []
    goal_reached = False
    H_cur = H_init
    warm_actions: Optional[torch.Tensor] = None
    t_total0 = time.perf_counter()

    for r in range(max_rounds):
        is_last_round = (r == max_rounds - 1)
        if (shrinking_active or adaptive_shrink) and H_cur < G + C:
            is_last_round = True

        h_plan = max(H_cur, G)
        max_rotary = model.predictor.rotary_seq_len
        if len(context_ids) + h_plan > max_rotary:
            if verbose:
                print(f"  [Round {r + 1}] Reached rotary cache limit ({max_rotary}); stopping.")
            break

        t0 = time.perf_counter()
        ctx_t = torch.tensor([context_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            z_ctx = model.encode(ctx_t)

        plan = plan_token_goal_actions(
            model=model,
            z_ctx=z_ctx,
            goal_ids=goal_t,
            horizon=h_plan,
            num_restarts=num_restarts,
            plan_steps=plan_steps,
            plan_lr=plan_lr,
            prior_weight=prior_weight,
            seed=seed + r * 997,
            init_actions=warm_actions,
            prompt_ids=ctx_t,
            rerank_a0=rerank_a0,
            rerank_bridge_weight=rerank_bridge_weight,
            rerank_goal_weight=rerank_goal_weight,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Non-latching cruise-then-land: shrink H only on rounds where goal CE stays
        # <= shrink_ce_threshold (or hits). If re-encoding pushes CE back above the
        # threshold mid-descent, HOLD current H so the planner retains bridge runway.
        if adaptive_shrink:
            shrink_this_round = (plan["final_goal_ce"] <= shrink_ce_threshold) or plan["goal_hit"]
        else:
            shrink_this_round = shrinking_active

        z_pred_ctx = plan["z_pred_ctx"]
        n_ctx_dec = z_pred_ctx.size(1) if z_pred_ctx is not None else 0
        planned_ids = plan["best_pred_ids"][n_ctx_dec:].tolist()
        planned_tail_text = tokenizer.decode(strip_bos(planned_ids))

        # Decide whether to immediately accept the full planned tail (fixed-H cruise + accept)
        early_accept = (
            (accept_on_hit and plan["goal_hit"])
            or (accept_ce_threshold > 0.0 and plan["final_goal_ce"] <= accept_ce_threshold)
        )

        # Decide how many tokens to commit on this round
        if max_rounds == 1:
            n_commit = len(planned_ids)
        elif early_accept:
            n_commit = len(planned_ids)
        elif is_last_round and accept_tail_on_final:
            n_commit = len(planned_ids)
        else:
            n_commit = min(C, len(planned_ids))

        step_committed = planned_ids[:n_commit]
        # If stop_on_goal is enabled and goal appears inside the committed chunk, trim cleanly after goal
        if stop_on_goal and _contains_subseq(step_committed, goal_ids):
            for idx in range(len(step_committed) - G + 1):
                if step_committed[idx:idx + G] == goal_ids:
                    step_committed = step_committed[:idx + G]
                    break

        committed_ids.extend(step_committed)
        context_ids.extend(step_committed)
        step_committed_text = tokenizer.decode(strip_bos(step_committed))

        log = RecedingStepLog(
            round_idx=r + 1,
            horizon_used=h_plan,
            init_goal_ce=plan["init_goal_ce"],
            final_goal_ce=plan["final_goal_ce"],
            ce_reduction_pct=plan["ce_reduction_pct"],
            goal_hit_in_plan=plan["goal_hit"],
            action_norm=plan["action_norm"],
            planned_tail_text=planned_tail_text,
            committed_text=step_committed_text,
            committed_ids=step_committed,
            elapsed_ms=elapsed_ms,
        )
        step_logs.append(log)

        if verbose:
            phase_tag = ""
            if early_accept:
                phase_tag = " | ACCEPT"
            elif adaptive_shrink:
                if is_last_round and H_cur < G + C:
                    phase_tag = " | TOUCHDOWN"
                elif shrink_this_round:
                    phase_tag = " | LANDING"
                elif H_cur < H_init:
                    phase_tag = " | HOLD"
                else:
                    phase_tag = " | CRUISE"
            elif accept_on_hit or accept_ce_threshold > 0.0:
                phase_tag = " | FINAL" if is_last_round else " | CRUISE"
            a0_str = ""
            if plan.get("a0_bridge_ce") is not None and plan.get("a0_goal_ce") is not None:
                a0_str = f" | a0(br={plan['a0_bridge_ce']:.2f}, gl={plan['a0_goal_ce']:.2f})"
            print(
                f"  [Round {log.round_idx:02d} | H={log.horizon_used:2d}{phase_tag} | {log.elapsed_ms:6.1f}ms] "
                f"CE: {log.init_goal_ce:.3f} -> {log.final_goal_ce:.3f} ({log.ce_reduction_pct:+.1f}%) | "
                f"plan_hit={log.goal_hit_in_plan} | ||a||={log.action_norm:.2f}{a0_str}"
            )
            print(f"    planned ({len(planned_ids)} tok) : {planned_tail_text!r}")
            print(f"    commit  ({len(step_committed)} tok) : {step_committed_text!r}")

        if _ends_with(committed_ids, goal_ids) or _contains_subseq(committed_ids, goal_ids):
            goal_reached = True
            if stop_on_goal:
                break

        if early_accept or is_last_round:
            break

        # Build aligned shifted-action warm-start for the next round (never falling back to a=0):
        # - When shrinking (H_next = H_cur - n_c): shift all remaining actions forward.
        # - When cruising/holding (H_next == H_cur): shift remaining bridge actions forward,
        #   keep the final G goal actions pinned at [H_cur - G : H_cur], and fill the n_c
        #   newly opened middle bridge slots with Gaussian exploration noise (not zero).
        n_c = len(step_committed)
        ba = plan["best_actions"][0].detach()  # (h_plan, D_a)
        if shrink_this_round:
            rem_actions = ba[n_c:]
            warm_actions = rem_actions if rem_actions.size(0) > 0 else None
            H_cur = max(G, H_cur - n_c)
        else:
            bridge_len = h_plan - G
            if bridge_len > 0:
                ws_gen = torch.Generator(device=ba.device)
                ws_gen.manual_seed(seed + r * 997 + 13)
                wa = torch.randn(ba.shape, generator=ws_gen, device=ba.device, dtype=ba.dtype) * 0.35
                b_rem = max(0, bridge_len - n_c)
                if b_rem > 0:
                    wa[:b_rem] = ba[n_c:bridge_len]
                wa[bridge_len:] = ba[bridge_len:]
                warm_actions = wa
            else:
                warm_actions = ba

    total_ms = (time.perf_counter() - t_total0) * 1000.0
    committed_text = tokenizer.decode(strip_bos(committed_ids))
    full_text = prompt + committed_text

    return RecedingPlanOutput(
        prompt=prompt,
        goal=goal,
        committed_ids=committed_ids,
        committed_text=committed_text,
        full_text=full_text,
        goal_reached=goal_reached,
        steps=step_logs,
        total_ms=total_ms,
    )


def run_single_test(
    model: LatentWorldModel,
    tokenizer,
    prompt: str,
    goal: str,
    args,
):
    bos_id = tokenizer.get_bos_token_id()
    prompt_ids = tokenizer.encode(prompt, prepend=bos_id)
    goal_ids = tokenizer.encode(goal)

    accept_on_hit = getattr(args, "accept_on_hit", False)
    accept_ce_threshold = getattr(args, "accept_ce_threshold", 0.0)
    accept_parts = []
    if accept_on_hit:
        accept_parts.append("hit")
    if accept_ce_threshold > 0.0:
        accept_parts.append(f"ce<={accept_ce_threshold}")
    accept_str = "+".join(accept_parts)

    mode_desc = (
        f"fixed-H cruise+accept MPC (H={args.horizon}, commit={args.commit_tokens}, rounds={args.receding_rounds}, accept={accept_str})"
        if (accept_parts and args.shrink_ce_threshold <= 0.0 and not args.shrink_horizon)
        else (
            f"adaptive cruise-then-land MPC (H={args.horizon}, commit={args.commit_tokens}, ce<={args.shrink_ce_threshold})"
            if args.shrink_ce_threshold > 0.0
            else (
                f"shrinking-horizon MPC (H={args.horizon}, commit={args.commit_tokens})"
                if args.shrink_horizon
                else (
                    f"receding-horizon MPC (H={args.horizon}, commit={args.commit_tokens}, rounds={args.receding_rounds})"
                    if args.receding_rounds > 1
                    else f"single-shot (H={args.horizon})"
                )
            )
        )
    )
    rerank_a0 = getattr(args, "rerank_a0", False)
    rerank_bw = getattr(args, "rerank_bridge_weight", 1.0)
    rerank_gw = getattr(args, "rerank_goal_weight", 1.0)
    rerank_tag = f" | rerank_a0(bw={rerank_bw}, gw={rerank_gw})" if rerank_a0 else ""
    print("\n" + "=" * 80)
    print(f"PROMPT : {prompt!r} ({len(prompt_ids)} tok incl. BOS)")
    print(f"GOAL   : {goal!r} ({len(goal_ids)} tok: {goal_ids})")
    print(
        f"MODE   : {mode_desc} | restarts={args.plan_restarts} | steps={args.plan_steps} "
        f"| lr={args.plan_lr} | beta={args.prior_weight}{rerank_tag}"
    )
    print("-" * 80)

    out = run_receding_horizon_plan(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        goal=goal,
        horizon=args.horizon,
        commit_tokens=args.commit_tokens,
        receding_rounds=args.receding_rounds,
        shrink_horizon=args.shrink_horizon,
        shrink_ce_threshold=args.shrink_ce_threshold,
        accept_on_hit=accept_on_hit,
        accept_ce_threshold=accept_ce_threshold,
        accept_tail_on_final=not args.strict_commit,
        stop_on_goal=not args.no_stop_on_goal,
        num_restarts=args.plan_restarts,
        plan_steps=args.plan_steps,
        plan_lr=args.plan_lr,
        prior_weight=args.prior_weight,
        seed=args.seed,
        rerank_a0=rerank_a0,
        rerank_bridge_weight=rerank_bw,
        rerank_goal_weight=rerank_gw,
        verbose=True,
    )

    print("-" * 80)
    print(f"FINAL PLANNED ({len(out.committed_ids)} tok, {out.total_ms:.1f}ms, goal_reached={out.goal_reached}):")
    print(f"  {out.full_text!r}")
    print(f"  (generated tail: {out.committed_text!r})")

    # True re-encoded a=0 evaluation: bridge fluency & un-cheat-able causal goal likelihood
    bridge_only_ids = out.committed_ids[:-len(goal_ids)] if len(out.committed_ids) >= len(goal_ids) else out.committed_ids
    true_b_ce, true_g_ce = evaluate_true_zero_ce(model, prompt_ids, bridge_only_ids, goal_ids)
    print(f"TRUE a=0 EVAL (re-encoded, zero action forcing):")
    print(f"  bridge_CE = {true_b_ce:.3f} | goal_CE(given planned bridge) = {true_g_ce:.3f}")

    if args.compare_zero or args.compare_prior > 0:
        total_gen = max(1, len(out.committed_ids))
        if args.compare_zero:
            _, zero_text = rollout_baseline(model, tokenizer, prompt_ids, horizon=total_gen, prior_std=0.0)
            print(f"ZERO-ACTION BASELINE (open-loop a=0, {total_gen} tok):")
            print(f"  {(prompt + zero_text)!r}")
            _, reenc_text = rollout_reencoded_zero_baseline(model, tokenizer, prompt_ids, horizon=total_gen)
            print(f"ZERO-ACTION BASELINE (re-encoded a=0, {total_gen} tok):")
            print(f"  {(prompt + reenc_text)!r}")
        for s_idx in range(args.compare_prior):
            _, prior_text = rollout_baseline(
                model, tokenizer, prompt_ids, horizon=total_gen, prior_std=1.0, seed=args.seed + 100 + s_idx
            )
            print(f"PRIOR SAMPLE #{s_idx + 1} (a~N(0,I), {total_gen} tok):")
            print(f"  {(prompt + prior_text)!r}")


def interactive_loop(model: LatentWorldModel, tokenizer, args):
    print("\n" + "=" * 80)
    print("LLWM Interactive Latent-Action Planner (Ctrl+C or empty prompt to quit)")
    print("Tip: press Enter on any numeric setting to keep the current default.")
    print("=" * 80)
    while True:
        try:
            prompt = input("\nPrompt > ")
            if not prompt.strip():
                print("Exiting.")
                break
            goal = input("Goal   > ")
            if not goal:
                print("Goal cannot be empty; try again.")
                continue
            h_in = input(f"Horizon [{args.horizon}] > ").strip()
            if h_in:
                args.horizon = int(h_in)
            r_in = input(f"Receding rounds (1=single-shot) [{args.receding_rounds}] > ").strip()
            if r_in:
                args.receding_rounds = int(r_in)
            if args.receding_rounds > 1 or args.shrink_horizon:
                c_in = input(f"Commit tokens per round [{args.commit_tokens}] > ").strip()
                if c_in:
                    args.commit_tokens = int(c_in)
            run_single_test(model, tokenizer, prompt, goal, args)
        except KeyboardInterrupt:
            print("\nExiting.")
            break
        except Exception as e:
            print(f"Error: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Load an LLWM checkpoint and run single-shot or receding-horizon latent-action planning."
    )
    # Checkpoint loading
    parser.add_argument("--checkpoint", type=str, default=None, help="direct path to model_XXXXXX.pt (overrides --model-tag)")
    parser.add_argument("--model-tag", type=str, default="world_d10", help="subfolder under $NANOCHAT_BASE_DIR/world_checkpoints/")
    parser.add_argument("--step", type=int, default=-1, help="checkpoint step to load (-1 = latest)")
    parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
    parser.add_argument("--synthetic-tokenizer", action="store_true", help="use offline byte tokenizer (for checkpoints trained with --synthetic-data)")

    # Prompt & Goal specification
    parser.add_argument("--prompt", type=str, default=None, help="input prompt string")
    parser.add_argument("--goal", type=str, default=None, help="target goal string (remember leading space for BPE words, e.g. ' Paris')")
    parser.add_argument("--interactive", action="store_true", help="launch interactive prompt/goal planning REPL")
    parser.add_argument("--eval-val", action="store_true", help="run full evaluate_planning validation & default prompt suite")

    # Horizon & Receding-Horizon MPC controls
    parser.add_argument("--horizon", type=int, default=4, help="planning horizon H in tokens per round (default: 4)")
    parser.add_argument("--commit-tokens", type=int, default=1, help="tokens accepted per receding round C (default: 1)")
    parser.add_argument("--receding-rounds", type=int, default=1, help="number of receding-horizon MPC rounds (1 = single-shot)")
    parser.add_argument("--shrink-horizon", action="store_true", help="shrink horizon by commit-tokens each round (closed-loop total length = H)")
    parser.add_argument("--shrink-ce-threshold", type=float, default=0.0, help="cruise-then-land MPC: keep horizon fixed until final_goal_ce <= threshold (or hit), then shrink to land (0 disables)")
    parser.add_argument("--accept-on-hit", action="store_true", help="fixed-H cruise+accept MPC: immediately accept full planned tail and stop whenever plan_hit is True")
    parser.add_argument("--accept-ce-threshold", type=float, default=0.0, help="fixed-H cruise+accept MPC: immediately accept full planned tail and stop when final_goal_ce <= threshold (0 disables)")
    parser.add_argument("--strict-commit", action="store_true", help="commit only --commit-tokens even on the final round instead of full planned tail")
    parser.add_argument("--no-stop-on-goal", action="store_true", help="do not stop receding loop early when goal tokens are committed")

    # Optimizer & Prior settings
    parser.add_argument("--plan-restarts", type=int, default=4, help="parallel candidate action trajectories K (default: 4)")
    parser.add_argument("--plan-steps", type=int, default=80, help="Adam optimization steps per planning round (default: 80)")
    parser.add_argument("--plan-lr", type=float, default=0.05, help="Adam learning rate for action optimization (default: 0.05)")
    parser.add_argument("--prior-weight", type=float, default=0.05, help="Gaussian prior penalty beta on actions (default: 0.05)")
    parser.add_argument("--rerank-a0", action="store_true", help="rerank K pure-2-term restarts via batched re-encoded a=0 (bridge_CE + goal_CE) fluency+causal score")
    parser.add_argument("--rerank-bridge-weight", type=float, default=1.0, help="bridge_CE weight in --rerank-a0 candidate selection (default: 1.0)")
    parser.add_argument("--rerank-goal-weight", type=float, default=1.0, help="true a=0 goal_CE weight in --rerank-a0 candidate selection (default: 1.0)")
    parser.add_argument("--seed", type=int, default=42, help="random seed")

    # Baseline comparisons
    parser.add_argument("--compare-zero", action="store_true", help="also print zero-action (a=0) rollout baseline")
    parser.add_argument("--compare-prior", type=int, default=0, help="also print N random prior-sampled (a~N(0,I)) rollouts")

    args = parser.parse_args()

    device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    device = torch.device(device_type)
    ckpt_dir, step = resolve_checkpoint(args.checkpoint, args.model_tag, args.step)
    print(f"Loading LLWM checkpoint from {ckpt_dir} @ step {step:06d} (device={device}, dtype={COMPUTE_DTYPE})...")
    model, tokenizer, meta = load_model_and_tokenizer(
        ckpt_dir, step, device, use_synthetic_tokenizer=args.synthetic_tokenizer
    )
    pcounts = model.num_scaling_params()
    print(
        f"Loaded model: d={model.config.n_layer}L x {model.config.n_embd}d | "
        f"enc/dec={model.config.enc_n_layer}L x {model.config.enc_n_embd}d | "
        f"D_z={model.config.latent_dim}, D_a={model.config.action_dim} | "
        f"total params={pcounts['total'] / 1e6:.2f}M"
    )

    if args.eval_val:
        from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit
        val_loader = tokenizing_distributed_data_loader_bos_bestfit(
            tokenizer, B=4, T=model.config.sequence_len, split="val", device=device
        )
        evaluate_planning(
            model=model,
            tokenizer=tokenizer,
            val_loader=val_loader,
            prompts=[(p, g, args.horizon) for (p, g, _) in DEFAULT_PLAN_PROMPTS],
            plan_horizon=args.horizon,
            plan_restarts=args.plan_restarts,
            plan_steps=args.plan_steps,
            plan_lr=args.plan_lr,
            plan_prior_weight=args.prior_weight,
            verbose=True,
        )

    if args.prompt is not None and args.goal is not None:
        run_single_test(model, tokenizer, args.prompt, args.goal, args)
    elif args.prompt is not None or args.goal is not None:
        parser.error("Provide both --prompt and --goal together (or use --interactive).")
    elif not args.eval_val and not args.interactive:
        # Default: run the built-in showcase prompts with current receding/horizon settings
        for p, g, h_def in DEFAULT_PLAN_PROMPTS:
            saved_h = args.horizon
            if args.horizon <= 0:
                args.horizon = h_def
            run_single_test(model, tokenizer, p, g, args)
            args.horizon = saved_h

    if args.interactive:
        interactive_loop(model, tokenizer, args)


if __name__ == "__main__":
    main()
