"""
Comprehensive unit tests for the Large Embedding World Model (LLWM):
- Nanochat original GPT body + AdaLN action conditioning + smear/backout/resid scalars
- Large Embedding Transformer (LeT) embedding prediction & wte nearest-neighbor readout
- Exact 3-loss objective: MSE (no stop-grad) + LeJEPA SIGReg (0.05) + Action KL (5e-3)
- Differentiable functional KV-cache + smear rollouts & latent-action planning
- MuonAdamW ZeRO-2 alignment & short training convergence without collapse
"""

import pytest
import torch

from nanochat.world_model import (
    EmbeddingWorldModel,
    EppsPulley,
    SIGReg,
    WorldModelConfig,
)
from nanochat.planning import (
    evaluate_planning,
    plan_text_prompt_to_goal,
    prefill_context_cache,
    rollout_world_model,
)
from scripts.world_train import _SyntheticTokenizer, synthetic_token_data_loader


def _tiny_config(**overrides) -> WorldModelConfig:
    defaults = dict(
        sequence_len=64,
        vocab_size=257,
        n_layer=4,
        n_head=4,
        n_kv_head=4,
        n_embd=256,
        window_pattern="L",
        action_dim=32,
        idm_hidden=128,
        sigreg_weight=0.05,
        sigreg_num_slices=128,
        sigreg_num_knots=17,
        sigreg_t_max=3.0,
        sigreg_group_size=64,
        sigreg_slice_chunk=64,
        kl_weight=5e-3,
        kl_free_bits=0.1,
    )
    defaults.update(overrides)
    return WorldModelConfig(**defaults)


def _build_model(cfg: WorldModelConfig) -> EmbeddingWorldModel:
    with torch.device("meta"):
        model = EmbeddingWorldModel(cfg)
    model.to_empty(device=torch.device("cpu"))
    model.init_weights()
    return model


def test_default_hyperparameters_and_exact_three_losses():
    default_cfg = WorldModelConfig()
    assert default_cfg.sigreg_weight == pytest.approx(0.05)
    assert default_cfg.kl_weight == pytest.approx(5e-3)

    torch.manual_seed(0)
    cfg = _tiny_config()
    model = _build_model(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    # Contiguous shifted batch like Nanochat dataloader
    seq = torch.randint(0, cfg.vocab_size, (2, 17))
    x, y = seq[:, :-1], seq[:, 1:]

    loss, metrics = model(x, y, sample_action=True)
    expected = (
        (1.0 - cfg.sigreg_weight) * metrics["pred_mse"]
        + cfg.sigreg_weight * metrics["sigreg"]
        + cfg.kl_weight * metrics["kl_loss"]
    )
    assert torch.allclose(loss.detach(), expected, atol=1e-5), (
        f"Total loss {loss.item()} != exact 3-loss sum {expected.item()}"
    )

    # Verify NO stop-gradient on MSE target: a token appearing ONLY at the final target position
    # must still receive a non-zero gradient in wte when sigreg_weight=0 and kl_weight=0.
    cfg_mse_only = _tiny_config(sigreg_weight=0.0, kl_weight=0.0)
    model_mse = _build_model(cfg_mse_only)
    seq_unique = torch.randint(0, 200, (2, 12))
    target_only_token = 250
    seq_unique[0, -1] = target_only_token
    loss_mse, _ = model_mse(seq_unique)
    loss_mse.backward()
    grad_target_only = model_mse.wte.weight.grad[target_only_token]
    assert grad_target_only.abs().sum().item() > 0.0, (
        "Target token embedding received zero gradient! MSE target must NOT be stop-grad."
    )


def test_epps_pulley_and_sigreg_matches_lejepa():
    torch.manual_seed(1)
    t_max, n_points, num_slices = 3.0, 17, 128
    ep = EppsPulley(t_max=t_max, n_points=n_points)

    # Verify exact LeJEPA trapezoidal quadrature weights on [0, t_max] doubled for [-t_max, t_max]
    dt = t_max / (n_points - 1)
    expected_t = torch.linspace(0.0, t_max, n_points)
    expected_phi = torch.exp(-0.5 * expected_t.square())
    expected_w = torch.full((n_points,), 2.0 * dt)
    expected_w[[0, -1]] = dt
    expected_w = expected_w * expected_phi
    assert torch.allclose(ep.t, expected_t)
    assert torch.allclose(ep.phi, expected_phi)
    assert torch.allclose(ep.weights, expected_w)

    # Verify exact parity with direct LeJEPA EppsPulley calculation
    proj = torch.randn(3, 64, num_slices)
    stat = ep(proj)
    assert stat.shape == (3, num_slices)
    xt = proj.unsqueeze(-1) * expected_t
    ref_err = (xt.cos().mean(dim=-3) - expected_phi).square() + xt.sin().mean(dim=-3).square()
    ref_stat = (ref_err @ expected_w) * 64.0
    assert torch.allclose(stat, ref_stat, atol=1e-5)

    # Anti-collapse test on 2D inputs
    sigreg = SIGReg(num_slices=512, num_knots=17, t_max=3.0, group_size=256, slice_chunk=128)
    e_gauss = torch.randn(256, 64, requires_grad=True)
    loss_gauss = sigreg(e_gauss)
    loss_gauss.backward()
    assert e_gauss.grad is not None and torch.isfinite(e_gauss.grad).all()

    e_collapsed = torch.ones(256, 64) * 0.1
    loss_collapsed = sigreg(e_collapsed)
    assert loss_collapsed.item() > 50.0 * loss_gauss.item(), (
        f"Expected collapsed loss ({loss_collapsed.item():.2f}) >> Gaussian loss ({loss_gauss.item():.2f})"
    )

    # Sequence-length invariance on 3D (B, T, D) inputs
    e_short = torch.randn(16, 16, 64) * 0.6
    e_long = torch.randn(16, 128, 64) * 0.6
    l_short = sigreg(e_short).item()
    l_long = sigreg(e_long).item()
    assert 0.5 < (l_long / l_short) < 2.0, (
        f"SIGReg should be invariant to T! T=16 -> {l_short:.3f}, T=128 -> {l_long:.3f}"
    )


def test_action_encoder_detaches_embeddings_and_kl():
    torch.manual_seed(2)
    cfg = _tiny_config(action_dim=32, kl_free_bits=0.1)
    model = _build_model(cfg)

    e_curr = torch.randn(2, 6, cfg.n_embd, requires_grad=True)
    e_next = torch.randn(2, 6, cfg.n_embd, requires_grad=True)

    action, kl_loss, kl_raw, mu, std = model.action_encoder(e_curr, e_next, sample=True)
    assert action.shape == (2, 6, cfg.action_dim)

    (action.square().mean() + kl_loss).backward()
    assert e_curr.grad is None, "e_curr must be detached inside ActionEncoder"
    assert e_next.grad is None, "e_next must be detached inside ActionEncoder"

    with torch.no_grad():
        model.action_encoder.mu_head.weight.zero_()
        model.action_encoder.logstd_head.weight.zero_()
        _, kl_loss0, kl_raw0, _, _ = model.action_encoder(e_curr.detach(), e_next.detach(), sample=False)
    assert abs(kl_raw0.item()) < 1e-6
    assert abs(kl_loss0.item() - cfg.action_dim * cfg.kl_free_bits) < 1e-5


def test_adaln_action_conditioning():
    torch.manual_seed(3)
    cfg = _tiny_config()
    model = _build_model(cfg)
    model.eval()
    e_in = torch.randn(2, 6, cfg.n_embd)
    a1 = torch.zeros(2, 6, cfg.action_dim)
    a2 = torch.randn(2, 6, cfg.action_dim) * 2.0
    with torch.no_grad():
        out1 = model.predictor(e_in, a1)
        out2 = model.predictor(e_in, a2)
    diff = (out1 - out2).abs().max().item()
    assert diff > 1e-5, f"AdaLN action conditioning had no effect on predictor output (diff={diff})"


def test_let_readout_exact_self_retrieval():
    torch.manual_seed(4)
    cfg = _tiny_config()
    model = _build_model(cfg)
    ids = torch.randint(0, cfg.vocab_size, (3, 12))
    with torch.no_grad():
        e = model.encode(ids)
        for metric in ("l2", "cosine"):
            recovered = model.readout(e, metric=metric)
            assert torch.equal(recovered, ids), f"LeT readout ({metric}) failed exact self-retrieval"


@pytest.mark.parametrize("window_pattern", ["L", "SSSL"])
def test_differentiable_cache_rollout_parity(window_pattern):
    torch.manual_seed(5)
    cfg = _tiny_config(window_pattern=window_pattern, sequence_len=32)
    model = _build_model(cfg)
    # Activate non-zero smear_lambda to verify smear parity across functional RolloutCache too
    with torch.no_grad():
        model.predictor.smear_lambda.fill_(0.35)
    model.eval()

    B, T_ctx, H = 2, 5, 4
    e_ctx = torch.randn(B, T_ctx, cfg.n_embd)
    actions_plan = torch.randn(B, H, cfg.action_dim, requires_grad=True)

    # Path A: functional RolloutCache rollout
    cache = prefill_context_cache(model, e_ctx)
    e_traj_kv = rollout_world_model(model, e_ctx[:, -1:], actions_plan, cache=cache)

    e_traj_kv.square().mean().backward()
    assert actions_plan.grad is not None and actions_plan.grad.abs().sum().item() > 0

    # Path B: naive full-sequence causal forward using the exact same actions
    with torch.no_grad():
        a_ctx = model.action_encoder.encode_mean(e_ctx[:, :-1], e_ctx[:, 1:])
        e_seq = e_ctx.clone()
        a_seq = a_ctx.clone()
        preds_full = []
        for h in range(H):
            a_step = actions_plan.detach()[:, h:h + 1]
            a_in = torch.cat([a_seq, a_step], dim=1)
            out = model.predictor(e_seq, a_in)
            e_next = out[:, -1:, :]
            preds_full.append(e_next)
            e_seq = torch.cat([e_seq, e_next], dim=1)
            a_seq = a_in
        e_traj_full = torch.cat(preds_full, dim=1)

    max_diff = (e_traj_kv.detach() - e_traj_full).abs().max().item()
    assert max_diff < 1e-4, f"RolloutCache diverged from full causal forward: max_diff={max_diff}"


def test_planning_reduces_goal_mse_and_decodes():
    torch.manual_seed(6)
    tokenizer = _SyntheticTokenizer()
    cfg = _tiny_config(vocab_size=tokenizer.get_vocab_size())
    model = _build_model(cfg)
    before_weights = [p.detach().clone() for p in model.parameters()]

    for goal in [".", " Paris"]:
        res = plan_text_prompt_to_goal(
            model,
            tokenizer=tokenizer,
            prompt="The capital of France is",
            goal=goal,
            horizon=4,
            num_restarts=2,
            plan_steps=20,
            plan_lr=0.1,
            prior_weight=5e-3,
        )
        assert res.final_goal_mse < res.init_goal_mse, (
            f"Planning failed to reduce goal MSE for goal={goal!r}: "
            f"{res.init_goal_mse:.4f} -> {res.final_goal_mse:.4f}"
        )
        assert isinstance(res.decoded_full, str)
        assert isinstance(res.decoded_plan, str)

    # Full evaluate_planning suite with synthetic val loader
    val_loader = ((vx, vy) for vx, vy, _ in synthetic_token_data_loader(tokenizer, B=2, T=32, device="cpu"))
    eval_out = evaluate_planning(
        model,
        tokenizer=tokenizer,
        val_loader=val_loader,
        prompts=[("The capital of France is", " Paris", 4)],
        val_batches=2,
        val_plan_samples=2,
        plan_context_tokens=8,
        plan_horizon=4,
        plan_restarts=2,
        plan_steps=15,
        verbose=False,
    )
    assert "val/pred_mse" in eval_out["metrics"]
    assert "val/sigreg" in eval_out["metrics"]
    assert "val/kl_raw" in eval_out["metrics"]
    assert "val/readout_acc" in eval_out["metrics"]
    assert "plan/prompt_final_goal_mse" in eval_out["metrics"]

    # Ensure model weights & requires_grad flags were not modified by planning
    for p, p0 in zip(model.parameters(), before_weights):
        assert p.requires_grad is True
        assert torch.equal(p.detach(), p0)


def test_training_step_zero2_alignment_and_non_collapse():
    torch.manual_seed(7)
    tokenizer = _SyntheticTokenizer()
    cfg = _tiny_config(vocab_size=tokenizer.get_vocab_size(), sequence_len=32, sigreg_group_size=64)
    model = _build_model(cfg)
    optimizer = model.setup_optimizer()

    # Verify every large AdamW param has shape[0] divisible by 8 (ZeRO-2 multi-GPU requirement)
    for group in optimizer.param_groups:
        if group["kind"] == "adamw":
            for p in group["params"]:
                if p.numel() >= 1024:
                    assert p.shape[0] % 8 == 0, (
                        f"Large AdamW param {p.shape} has shape[0] not divisible by 8 for multi-GPU ZeRO-2"
                    )

    loader = synthetic_token_data_loader(tokenizer, B=4, T=32, device="cpu")
    x, y, _ = next(loader)
    loss0, m0 = model(x, y)
    assert torch.isfinite(loss0)
    loss0.backward()

    # Note: smear_lambda starts at 0 so smear_gate receives 0 grad on step 0 unless smear_lambda != 0,
    # while every parameter should have a non-None finite gradient tensor.
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Parameter {name} received no gradient!"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {name}"

    optimizer.step()
    model.zero_grad(set_to_none=True)

    # Short 12-step optimization: MSE should decrease and embeddings must NOT collapse (z_bt_std > 0.5)
    init_mse = m0["pred_mse"].item()
    last_m = m0
    for _ in range(12):
        x, y, _ = next(loader)
        loss, last_m = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        model.zero_grad(set_to_none=True)

    assert last_m["pred_mse"].item() < init_mse, (
        f"Expected MSE to decrease over training ({init_mse:.4f} -> {last_m['pred_mse'].item():.4f})"
    )
    assert last_m["z_bt_std"].item() > 0.5, (
        f"Embeddings collapsed! z_bt_std={last_m['z_bt_std'].item():.4f}"
    )
