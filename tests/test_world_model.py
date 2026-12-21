"""
Comprehensive unit tests for the Byte-Level Latent-Action World Model,
SIGReg (arXiv:2511.08544), causal 1D-Conv encoder/decoder, free-bits KL
action encoder, differentiable KV-cache planning, and ClimbMix byte dataloader.
"""

import tempfile
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from nanochat.byte_dataloader import (
    BOS_BYTE,
    BYTE_VOCAB_SIZE,
    align_bytes,
    byte_distributed_data_loader_with_state_bos_bestfit,
    decode_bytes_to_text,
    encode_text_to_bytes,
)
from nanochat.world_model import ByteWorldModel, SIGReg, WorldModelConfig
from nanochat.planning import (
    evaluate_planning,
    plan_text_prompt_to_goal,
    prefill_context_kv,
    rollout_world_model,
)


def _tiny_config(**overrides) -> WorldModelConfig:
    defaults = dict(
        encoder_strides=(2, 2, 2),
        max_word_len=32,
        latent_dim=None,  # defaults to n_embd (256)
        action_dim=32,
        enc_base_dim=64,
        idm_hidden=128,
        n_layer=4,
        n_head=4,
        n_kv_head=4,
        n_embd=256,
        window_pattern="L",
        sigreg_num_slices=128,
        sigreg_num_knots=17,
        sigreg_t_max=3.0,
        sigreg_slice_chunk=64,
        kl_weight=1e-3,
        kl_free_bits=0.1,
    )
    defaults.update(overrides)
    return WorldModelConfig(**defaults)


def _build_model(cfg: WorldModelConfig) -> ByteWorldModel:
    with torch.device("meta"):
        model = ByteWorldModel(cfg)
    model.to_empty(device=torch.device("cpu"))
    model.init_weights()
    return model


def test_encoder_strict_causality():
    torch.manual_seed(0)
    cfg = _tiny_config(encoder_strides=(2, 2, 2))
    model = _build_model(cfg)
    model.eval()
    S = cfg.total_stride  # 8
    T = 10
    x1 = torch.randint(0, BYTE_VOCAB_SIZE, (2, T * S))
    x2 = x1.clone()
    # Mutate all bytes strictly after chunk t_cut=4 (i.e. indices >= 5*S)
    t_cut = 4
    x2[:, (t_cut + 1) * S:] = (x2[:, (t_cut + 1) * S:] + 13) % BYTE_VOCAB_SIZE

    with torch.no_grad():
        z1 = model.encode(x1)
        z2 = model.encode(x2)

    assert z1.shape == (2, T, cfg.latent_dim)
    max_diff_prefix = (z1[:, :t_cut + 1] - z2[:, :t_cut + 1]).abs().max().item()
    assert max_diff_prefix == 0.0, f"Encoder leaked future bytes! max_diff={max_diff_prefix}"
    max_diff_suffix = (z1[:, t_cut + 1:] - z2[:, t_cut + 1:]).abs().max().item()
    assert max_diff_suffix > 1e-4, "Encoder output should respond to mutated suffix bytes"


def test_decoder_strict_causality():
    torch.manual_seed(1)
    cfg = _tiny_config(encoder_strides=(2, 2, 2))
    model = _build_model(cfg)
    model.eval()
    S = cfg.total_stride
    T = 8
    z1 = torch.randn(2, T, cfg.latent_dim)
    z2 = z1.clone()
    t_cut = 3
    z2[:, t_cut + 1:] = torch.randn_like(z2[:, t_cut + 1:])

    with torch.no_grad():
        logits1 = model.decode(z1)
        logits2 = model.decode(z2)

    assert logits1.shape == (2, T * S, BYTE_VOCAB_SIZE)
    max_diff_prefix = (logits1[:, :(t_cut + 1) * S] - logits2[:, :(t_cut + 1) * S]).abs().max().item()
    assert max_diff_prefix == 0.0, f"Decoder leaked future latents! max_diff={max_diff_prefix}"


def test_action_encoder_detaches_words_and_free_bits_kl():
    torch.manual_seed(2)
    cfg = _tiny_config(action_dim=32, kl_free_bits=0.1)
    model = _build_model(cfg)

    z_curr = torch.randn(2, 6, cfg.latent_dim, requires_grad=True)
    z_next = torch.randn(2, 6, cfg.latent_dim, requires_grad=True)

    action, kl_loss, kl_raw, mu, std = model.action_encoder(z_curr, z_next, sample=True)
    assert action.shape == (2, 6, cfg.action_dim)

    # Backprop through action & kl_loss must NOT send gradients into z_curr or z_next
    (action.square().mean() + kl_loss).backward()
    assert z_curr.grad is None, "z_curr must be detached inside ActionEncoder"
    assert z_next.grad is None, "z_next must be detached inside ActionEncoder"

    # With zero heads (mu=0, logstd=0 -> std=1), kl_raw == 0 and kl_loss == action_dim * free_bits
    with torch.no_grad():
        model.action_encoder.mu_head.weight.zero_()
        model.action_encoder.logstd_head.weight.zero_()
        _, kl_loss0, kl_raw0, _, _ = model.action_encoder(z_curr.detach(), z_next.detach(), sample=False)
    assert abs(kl_raw0.item()) < 1e-6
    assert abs(kl_loss0.item() - cfg.action_dim * cfg.kl_free_bits) < 1e-5


def test_sigreg_prevents_collapse():
    torch.manual_seed(3)
    sigreg = SIGReg(num_slices=512, num_knots=17, t_max=3.0, slice_chunk=128)

    # 2D input anti-collapse check
    z_gauss = torch.randn(512, 64, requires_grad=True)
    loss_gauss = sigreg(z_gauss)
    loss_gauss.backward()
    assert z_gauss.grad is not None and torch.isfinite(z_gauss.grad).all()

    z_collapsed = torch.ones(512, 64) * 0.1
    loss_collapsed = sigreg(z_collapsed)
    assert loss_collapsed.item() > 50.0 * loss_gauss.item(), (
        f"Expected collapsed loss ({loss_collapsed.item():.2f}) >> Gaussian loss ({loss_gauss.item():.2f})"
    )

    # 3D sequence (B, T, D): per-timestep SIGReg must be invariant to sequence length T
    z_short = torch.randn(16, 16, 64) * 0.6
    z_long = torch.randn(16, 128, 64) * 0.6
    l_short = sigreg(z_short).item()
    l_long = sigreg(z_long).item()
    assert 0.5 < (l_long / l_short) < 2.0, (
        f"Per-timestep SIGReg should not scale with T! T=16 -> {l_short:.3f}, T=128 -> {l_long:.3f}"
    )


def test_no_sigreg_uses_stopgrad_mse():
    torch.manual_seed(8)
    cfg = _tiny_config(use_sigreg=False, sigreg_weight=0.0, recon_weight=0.0)
    model = _build_model(cfg)
    x = torch.randint(0, BYTE_VOCAB_SIZE, (2, 10 * cfg.total_stride))

    # Hook on encoder output z to verify z[:, -1] receives ZERO gradient when
    # use_sigreg=False and recon_weight=0 (since z_next is stop-grad in MSE and ActionEncoder)
    z_holder = {}
    def _save_z_grad(module, inp, out):
        out.retain_grad()
        z_holder["z"] = out
    handle = model.encoder.register_forward_hook(_save_z_grad)
    try:
        loss, metrics = model(x)
        assert metrics["sigreg"].item() == 0.0
        loss.backward()
        z_grad = z_holder["z"].grad
        assert z_grad is not None
        # Last word z[:, -1] only appears as MSE target z_next and ActionEncoder target (both detached)
        assert z_grad[:, -1].abs().max().item() == 0.0, "Expected stop-grad on z_next when use_sigreg=False"
        # Earlier words z[:, :-1] still receive gradients through predictor input
        assert z_grad[:, :-1].abs().max().item() > 0.0
    finally:
        handle.remove()

    # With normal recon_weight=1.0, encoder output is unit-RMS normalized (prevents scale explosion)
    # and all parameters receive finite gradients
    cfg_full = _tiny_config(use_sigreg=False, sigreg_weight=0.0)
    model_full = _build_model(cfg_full)
    with torch.no_grad():
        z_normed = model_full.encode(x).float()
        rms = z_normed.pow(2).mean(dim=-1).sqrt()
        assert torch.allclose(rms, torch.ones_like(rms), atol=1e-4), "Expected unit-RMS z when use_sigreg=False"
    loss2, metrics2 = model_full(x)
    assert metrics2["sigreg"].item() == 0.0
    loss2.backward()
    for name, p in model_full.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad in {name}"


def test_adaln_action_conditioning():
    torch.manual_seed(7)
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


def test_encoder_progressive_width_to_transformer_and_param_bulk():
    # Verify channel pyramid gradually widens from byte level up to Transformer width n_embd
    cfg_d4 = _tiny_config(n_layer=4, n_embd=256, n_head=4, n_kv_head=4)
    assert cfg_d4.encoder_channels == (64, 128, 192, 256)
    assert cfg_d4.latent_dim == 256
    with torch.device("meta"):
        m_d4 = ByteWorldModel(cfg_d4)
    assert m_d4.encoder.channels == (64, 128, 192, 256)
    assert m_d4.decoder.channels == (256, 192, 128, 64)
    c4 = m_d4.num_scaling_params()
    assert c4["transformer_total"] / c4["total"] > 0.70

    cfg_d12 = WorldModelConfig(n_layer=12, n_embd=768, n_head=6, n_kv_head=6)
    assert cfg_d12.encoder_channels == (192, 384, 576, 768)
    assert cfg_d12.latent_dim == 768
    with torch.device("meta"):
        m_d12 = ByteWorldModel(cfg_d12)
    assert m_d12.encoder.channels == (192, 384, 576, 768)
    assert m_d12.decoder.channels == (768, 576, 384, 192)
    c12 = m_d12.num_scaling_params()
    assert c12["transformer_total"] / c12["total"] > 0.85


@pytest.mark.parametrize("window_pattern", ["L", "SSSL"])
def test_differentiable_kv_cache_rollout_parity(window_pattern):
    torch.manual_seed(4)
    cfg = _tiny_config(window_pattern=window_pattern, max_word_len=32)
    model = _build_model(cfg)
    model.eval()

    B, T_ctx, H = 2, 5, 4
    z_ctx = torch.randn(B, T_ctx, cfg.latent_dim)
    actions_plan = torch.randn(B, H, cfg.action_dim, requires_grad=True)

    # Path A: functional KV-cache rollout
    past_kv = prefill_context_kv(model, z_ctx)
    z_traj_kv = rollout_world_model(model, z_ctx[:, -1:], actions_plan, past_kv=past_kv)

    # Verify differentiability w.r.t. planned actions
    z_traj_kv.square().mean().backward()
    assert actions_plan.grad is not None and actions_plan.grad.abs().sum().item() > 0

    # Path B: naive full-sequence causal teacher-forced rollout using the same actions
    with torch.no_grad():
        a_ctx = model.action_encoder.encode_mean(z_ctx[:, :-1], z_ctx[:, 1:])
        z_seq = z_ctx.clone()
        a_seq = a_ctx.clone()
        preds_full = []
        for h in range(H):
            a_step = actions_plan.detach()[:, h:h + 1]
            a_in = torch.cat([a_seq, a_step], dim=1)
            z_in = z_seq
            out = model.predictor(z_in, a_in)
            z_next = out[:, -1:, :]
            preds_full.append(z_next)
            z_seq = torch.cat([z_seq, z_next], dim=1)
            a_seq = a_in
        z_traj_full = torch.cat(preds_full, dim=1)

    max_diff = (z_traj_kv.detach() - z_traj_full).abs().max().item()
    assert max_diff < 1e-4, f"KV cache rollout diverged from full causal forward: max_diff={max_diff}"


def test_planning_reduces_goal_mse_and_decodes():
    torch.manual_seed(5)
    cfg = _tiny_config()
    model = _build_model(cfg)
    before_weights = [p.detach().clone() for p in model.parameters()]

    for goal in [".", " Paris"]:
        res = plan_text_prompt_to_goal(
            model,
            prompt="The capital of France is",
            goal=goal,
            horizon=3,
            num_restarts=2,
            plan_steps=20,
            plan_lr=0.1,
            prior_weight=1e-3,
        )
        assert res.final_goal_mse < res.init_goal_mse, (
            f"Planning failed to reduce goal MSE for goal={goal!r}: "
            f"{res.init_goal_mse:.4f} -> {res.final_goal_mse:.4f}"
        )
        assert isinstance(res.decoded_full, str)
        assert isinstance(res.decoded_plan, str)

    # Ensure model weights & requires_grad flags were not modified by planning
    for p, p0 in zip(model.parameters(), before_weights):
        assert p.requires_grad is True
        assert torch.equal(p.detach(), p0)


def test_training_step_and_zero2_alignment():
    torch.manual_seed(6)
    cfg = _tiny_config()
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

    x = torch.randint(0, BYTE_VOCAB_SIZE, (2, 16 * cfg.total_stride))
    loss, metrics = model(x)
    assert torch.isfinite(loss)
    loss.backward()

    # Every single parameter must receive a finite gradient
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Parameter {name} received no gradient!"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {name}"

    optimizer.step()
    model.zero_grad(set_to_none=True)


def test_byte_parquet_dataloader_roundtrip():
    with tempfile.TemporaryDirectory() as tmpdir:
        texts = [
            "Hello world! ClimbMix byte sequence packing test.",
            "Another document with unicode café and punctuation.",
            "Short doc.",
        ] * 50
        table = pa.table({"text": texts})
        pq.write_table(table, f"{tmpdir}/shard_00000.parquet")
        pq.write_table(table, f"{tmpdir}/shard_00001.parquet")

        loader = byte_distributed_data_loader_with_state_bos_bestfit(
            B=4, L_bytes=64, split="train", stride=8, device="cpu", buffer_size=16, data_dir=tmpdir
        )
        batch, state = next(loader)
        assert batch.shape == (4, 64)
        assert (batch[:, 0] == BOS_BYTE).all(), "Every BOS-aligned row must start with BOS_BYTE"
        assert batch.min().item() >= 0 and batch.max().item() < BYTE_VOCAB_SIZE
        decoded = decode_bytes_to_text(batch[0])
        assert "ClimbMix" in decoded or "document" in decoded or "Short" in decoded
        assert state["epoch"] == 1
