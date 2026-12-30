"""
Comprehensive unit tests for the Continuous Latent-Space Language World Model (LLWM):
- CausalTextEncoder (~1/8 main Transformer size) -> continuous contextual latents
- LeJEPA SIGReg applied properly on encoder representations
- ActionEncoder (Inverse Dynamics Model) on consecutive detached latents + free-bits KL
- CausalLatentTransformer (Main Body) with AdaLN action conditioning + MSE next-latent prediction
- CausalTextDecoder (same size as encoder) sitting on top of predictor with end-to-end CE
- Differentiable functional KV-cache + smear rollouts & latent-action planning
- MuonAdamW ZeRO-2 alignment & short training convergence without collapse
"""

import pytest
import torch

from nanochat.world_model import (
    EppsPulley,
    LatentWorldModel,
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
        ce_weight=1.0,
    )
    defaults.update(overrides)
    return WorldModelConfig(**defaults)


def _build_model(cfg: WorldModelConfig) -> LatentWorldModel:
    with torch.device("meta"):
        model = LatentWorldModel(cfg)
    model.to_empty(device=torch.device("cpu"))
    model.init_weights()
    return model


def test_encoder_decoder_1_to_8_scaling_and_symmetry():
    # d20: 20 layers x 1280 -> encoder/decoder auto 10 layers x 640 (exact 1:8 matrix ratio)
    cfg_d20 = WorldModelConfig(n_layer=20, n_head=10, n_kv_head=10, n_embd=1280)
    assert cfg_d20.enc_n_layer == 10
    assert cfg_d20.enc_n_embd == 640
    assert cfg_d20.enc_n_head == 5
    assert cfg_d20.latent_dim == 640
    with torch.device("meta"):
        m_d20 = LatentWorldModel(cfg_d20)
    pc_d20 = m_d20.num_scaling_params()
    assert pc_d20["encoder_matrices"] == pc_d20["decoder_matrices"]
    assert pc_d20["encoder_total"] == pc_d20["decoder_total"]
    assert pc_d20["encoder_matrices"] / pc_d20["predictor_matrices"] == pytest.approx(0.125, rel=1e-6)

    # d26 (~864M main Transformer): encoder & decoder should each be ~100M (~1:8 ratio)
    cfg_d26 = WorldModelConfig(n_layer=26, n_head=13, n_kv_head=13, n_embd=1664)
    assert cfg_d26.enc_n_layer == 13
    assert cfg_d26.enc_n_embd == 768
    with torch.device("meta"):
        m_d26 = LatentWorldModel(cfg_d26)
    pc_d26 = m_d26.num_scaling_params()
    assert pc_d26["encoder_matrices"] == pc_d26["decoder_matrices"]
    assert 800_000_000 <= pc_d26["predictor_total"] <= 950_000_000
    assert 80_000_000 <= pc_d26["encoder_total"] <= 140_000_000
    assert pc_d26["encoder_total"] == pc_d26["decoder_total"]


def test_causal_encoder_and_decoder_causality_and_contextuality():
    torch.manual_seed(0)
    cfg = _tiny_config()
    model = _build_model(cfg)
    # Give non-zero output projection weights in blocks so attention actually mixes context
    with torch.no_grad():
        for block in model.encoder.h:
            block.attn.c_proj.weight.normal_(0.0, 0.05)
        for block in model.decoder.h:
            block.attn.c_proj.weight.normal_(0.0, 0.05)
    model.eval()

    ids_a = torch.tensor([[10, 20, 30, 40, 50, 60]])
    ids_b = torch.tensor([[10, 20, 30, 99, 50, 60]])  # differs starting at index 3
    with torch.no_grad():
        z_a = model.encode(ids_a)
        z_b = model.encode(ids_b)

    # Strictly causal: positions 0..2 must be identical
    assert torch.allclose(z_a[:, :3], z_b[:, :3], atol=1e-6), "Encoder leaked future token information!"
    # Contextual continuous space: position 4 has identical token (50) in both, but different prefix -> different latent
    assert (z_a[:, 4] - z_b[:, 4]).abs().max().item() > 1e-4, "Encoder latent is not contextual!"

    # Causal decoder check
    z_dec_a = torch.randn(1, 6, cfg.latent_dim)
    z_dec_b = z_dec_a.clone()
    z_dec_b[:, 3:] = torch.randn(1, 3, cfg.latent_dim)
    with torch.no_grad():
        logits_a = model.decode(z_dec_a)
        logits_b = model.decode(z_dec_b)
    assert logits_a.shape == (1, 6, cfg.vocab_size)
    assert torch.allclose(logits_a[:, :3], logits_b[:, :3], atol=1e-5), "Decoder leaked future latent information!"
    assert logits_a.abs().max().item() <= cfg.logit_softcap + 1e-5


def test_default_hyperparameters_and_end_to_end_losses():
    default_cfg = WorldModelConfig()
    assert default_cfg.sequence_len == 1024
    assert default_cfg.sigreg_weight == pytest.approx(0.05)
    assert default_cfg.kl_weight == pytest.approx(5e-3)
    assert default_cfg.ce_weight == pytest.approx(1.0)

    torch.manual_seed(0)
    cfg = _tiny_config()
    model = _build_model(cfg)
    seq = torch.randint(0, cfg.vocab_size, (2, 17))
    x, y = seq[:, :-1], seq[:, 1:]

    loss, metrics = model(x, y, sample_action=True, compute_decode_metrics=True)
    expected = (
        (1.0 - cfg.sigreg_weight) * metrics["pred_mse"]
        + cfg.sigreg_weight * metrics["sigreg"]
        + cfg.kl_weight * metrics["kl_loss"]
        + cfg.ce_weight * metrics["ce_loss"]
        + cfg.rollout_weight * ((1.0 - cfg.sigreg_weight) * metrics["rollout_mse"] + cfg.ce_weight * metrics["rollout_ce"])
    )
    assert torch.allclose(loss.detach(), expected, atol=1e-5), (
        f"Total loss {loss.item()} != exact loss sum {expected.item()}"
    )
    assert "decode_acc" in metrics
    assert "ce_zero" in metrics
    assert "rollout_mse" in metrics and metrics["rollout_mse"].item() > 0.0

    # Verify NO stop-gradient on MSE target: a token appearing ONLY at the final target position
    # must still receive a non-zero gradient in encoder.wte when sigreg_weight=0, kl_weight=0, ce_weight=0.
    cfg_mse_only = _tiny_config(sigreg_weight=0.0, kl_weight=0.0, ce_weight=0.0)
    model_mse = _build_model(cfg_mse_only)
    seq_unique = torch.randint(0, 200, (2, 12))
    target_only_token = 250
    seq_unique[0, -1] = target_only_token
    loss_mse, _ = model_mse(seq_unique)
    loss_mse.backward()
    grad_target_only = model_mse.encoder.wte.weight.grad[target_only_token]
    assert grad_target_only.abs().sum().item() > 0.0, (
        "Target token received zero gradient in encoder! MSE target must NOT be stop-grad."
    )

    # Verify end-to-end CE flows through decoder(z_pred) into predictor & encoder
    model_ce = _build_model(_tiny_config(sigreg_weight=0.0, kl_weight=0.0, ce_weight=1.0))
    _, m_ce = model_ce(x, y, sample_action=False, return_outputs=True)
    # Run CE alone directly from decoder(z_pred)
    z = model_ce.encode(seq)
    a, _, _, _, _ = model_ce.action_encoder(z[:, :-1], z[:, 1:], sample=False)
    z_pred = model_ce.predictor(z[:, :-1], a)
    logits = model_ce.decode(z_pred)
    ce_only = torch.nn.functional.cross_entropy(logits.reshape(-1, cfg.vocab_size), y.reshape(-1))
    ce_only.backward()
    assert model_ce.predictor.pred_head.weight.grad.abs().sum().item() > 0.0
    assert model_ce.encoder.out_proj.weight.grad.abs().sum().item() > 0.0


def test_epps_pulley_and_sigreg_matches_lejepa():
    torch.manual_seed(1)
    t_max, n_points, num_slices = 3.0, 17, 128
    ep = EppsPulley(t_max=t_max, n_points=n_points)

    dt = t_max / (n_points - 1)
    expected_t = torch.linspace(0.0, t_max, n_points)
    expected_phi = torch.exp(-0.5 * expected_t.square())
    expected_w = torch.full((n_points,), 2.0 * dt)
    expected_w[[0, -1]] = dt
    expected_w = expected_w * expected_phi
    assert torch.allclose(ep.t, expected_t)
    assert torch.allclose(ep.phi, expected_phi)
    assert torch.allclose(ep.weights, expected_w)

    proj = torch.randn(3, 64, num_slices)
    stat = ep(proj)
    assert stat.shape == (3, num_slices)
    xt = proj.unsqueeze(-1) * expected_t
    ref_err = (xt.cos().mean(dim=-3) - expected_phi).square() + xt.sin().mean(dim=-3).square()
    ref_stat = (ref_err @ expected_w) * 64.0
    assert torch.allclose(stat, ref_stat, atol=1e-5)

    sigreg = SIGReg(num_slices=512, num_knots=17, t_max=3.0, group_size=256, slice_chunk=128)
    z_gauss = torch.randn(256, 64, requires_grad=True)
    loss_gauss = sigreg(z_gauss)
    loss_gauss.backward()
    assert z_gauss.grad is not None and torch.isfinite(z_gauss.grad).all()

    z_collapsed = torch.ones(256, 64) * 0.1
    loss_collapsed = sigreg(z_collapsed)
    assert loss_collapsed.item() > 50.0 * loss_gauss.item(), (
        f"Expected collapsed loss ({loss_collapsed.item():.2f}) >> Gaussian loss ({loss_gauss.item():.2f})"
    )

    z_short = torch.randn(16, 16, 64) * 0.6
    z_long = torch.randn(16, 128, 64) * 0.6
    l_short = sigreg(z_short).item()
    l_long = sigreg(z_long).item()
    assert 0.5 < (l_long / l_short) < 2.0, (
        f"SIGReg should be invariant to T! T=16 -> {l_short:.3f}, T=128 -> {l_long:.3f}"
    )


def test_action_encoder_detaches_latents_and_kl():
    torch.manual_seed(2)
    cfg = _tiny_config(action_dim=32, kl_free_bits=0.1)
    model = _build_model(cfg)

    z_curr = torch.randn(2, 6, cfg.latent_dim, requires_grad=True)
    z_next = torch.randn(2, 6, cfg.latent_dim, requires_grad=True)

    action, kl_loss, kl_raw, mu, std = model.action_encoder(z_curr, z_next, sample=True)
    assert action.shape == (2, 6, cfg.action_dim)

    (action.square().mean() + kl_loss).backward()
    assert z_curr.grad is None, "z_curr must be detached inside ActionEncoder"
    assert z_next.grad is None, "z_next must be detached inside ActionEncoder"

    with torch.no_grad():
        model.action_encoder.mu_head.weight.zero_()
        if model.action_encoder.logstd_head is not None:
            model.action_encoder.logstd_head.weight.zero_()
        _, kl_loss0, kl_raw0, _, _ = model.action_encoder(z_curr.detach(), z_next.detach(), sample=False)
    assert abs(kl_raw0.item()) < 1e-6
    assert abs(kl_loss0.item() - cfg.action_dim * cfg.kl_free_bits) < 1e-5


def test_adaln_action_conditioning():
    torch.manual_seed(3)
    cfg = _tiny_config()
    model = _build_model(cfg)
    model.eval()
    z_in = torch.randn(2, 6, cfg.latent_dim)
    a1 = torch.zeros(2, 6, cfg.action_dim)
    a2 = torch.randn(2, 6, cfg.action_dim) * 2.0
    with torch.no_grad():
        out1 = model.predictor(z_in, a1)
        out2 = model.predictor(z_in, a2)
    diff = (out1 - out2).abs().max().item()
    assert diff > 1e-5, f"AdaLN action conditioning had no effect on predictor output (diff={diff})"


@pytest.mark.parametrize("window_pattern", ["L", "SSSL"])
def test_differentiable_cache_rollout_parity(window_pattern):
    torch.manual_seed(5)
    cfg = _tiny_config(window_pattern=window_pattern, sequence_len=32)
    model = _build_model(cfg)
    with torch.no_grad():
        model.predictor.smear_lambda.fill_(0.35)
    model.eval()

    B, T_ctx, H = 2, 5, 4
    z_ctx = torch.randn(B, T_ctx, cfg.latent_dim)
    actions_plan = torch.randn(B, H, cfg.action_dim, requires_grad=True)

    # Path A: functional RolloutCache rollout
    cache = prefill_context_cache(model, z_ctx)
    z_traj_kv = rollout_world_model(model, z_ctx[:, -1:], actions_plan, cache=cache)

    z_traj_kv.square().mean().backward()
    assert actions_plan.grad is not None and actions_plan.grad.abs().sum().item() > 0

    # Path B: naive full-sequence causal forward using the exact same actions
    with torch.no_grad():
        a_ctx = model.action_encoder.encode_mean(z_ctx[:, :-1], z_ctx[:, 1:])
        z_seq = z_ctx.clone()
        a_seq = a_ctx.clone()
        preds_full = []
        for h in range(H):
            a_step = actions_plan.detach()[:, h:h + 1]
            a_in = torch.cat([a_seq, a_step], dim=1)
            out = model.predictor(z_seq, a_in)
            z_next = out[:, -1:, :]
            preds_full.append(z_next)
            z_seq = torch.cat([z_seq, z_next], dim=1)
            a_seq = a_in
        z_traj_full = torch.cat(preds_full, dim=1)

    max_diff = (z_traj_kv.detach() - z_traj_full).abs().max().item()
    assert max_diff < 1e-4, f"RolloutCache diverged from full causal forward: max_diff={max_diff}"


def test_planning_reduces_goal_loss_and_decodes():
    torch.manual_seed(6)
    tokenizer = _SyntheticTokenizer()
    cfg = _tiny_config(vocab_size=tokenizer.get_vocab_size())
    model = _build_model(cfg)

    # Warm up a few steps so lm_head / AdaLN move off their 1e-3 near-zero init
    opt = model.setup_optimizer()
    train_loader = synthetic_token_data_loader(tokenizer, B=2, T=32, device="cpu")
    for _ in range(3):
        tx, ty, _ = next(train_loader)
        opt.zero_grad(set_to_none=True)
        loss, _ = model(tx, ty)
        loss.backward()
        opt.step()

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
        assert res.final_goal_ce < res.init_goal_ce, (
            f"Planning failed to reduce goal CE for goal={goal!r}: "
            f"{res.init_goal_ce:.4f} -> {res.final_goal_ce:.4f}"
        )
        assert isinstance(res.goal_hit, bool)
        assert isinstance(res.decoded_full, str)
        assert isinstance(res.decoded_prompt, str)
        assert isinstance(res.decoded_plan, str)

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
    assert "val/ce_loss" in eval_out["metrics"]
    assert "val/decode_acc" in eval_out["metrics"]
    assert "val/plan_final_goal_mse" in eval_out["metrics"]
    assert "plan/prompt_final_goal_ce" in eval_out["metrics"]
    assert "plan/prompt_goal_hit_rate" in eval_out["metrics"]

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

    for name, p in model.named_parameters():
        assert p.grad is not None, f"Parameter {name} received no gradient!"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {name}"

    optimizer.step()
    model.zero_grad(set_to_none=True)

    # Short 12-step optimization: both MSE and CE should decrease and encoder latents must NOT collapse
    init_mse = m0["pred_mse"].item()
    init_ce = m0["ce_loss"].item()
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
    assert last_m["ce_loss"].item() < init_ce, (
        f"Expected Decoder CE to decrease over training ({init_ce:.4f} -> {last_m['ce_loss'].item():.4f})"
    )
    assert last_m["z_bt_std"].item() > 0.5, (
        f"Encoder latents collapsed! z_bt_std={last_m['z_bt_std'].item():.4f}"
    )
