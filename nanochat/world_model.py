"""
Byte-level World Model built on nanochat.

Architecture:
1. ByteConvEncoder: Fast causal 1D-Conv encoder with stacked small strides that
   gradually grows its receptive field and downsamples raw UTF-8 byte sequences
   (0..255 + BOS=256) into semantic word-level latent representations z_t.
2. ActionEncoder (Inverse Dynamics Model): Takes consecutive detached encoder
   representations (sg(z_t), sg(z_{t+1})) and predicts a Gaussian latent action
   posterior q(a_t | z_t, z_{t+1}) regularized with free-bits KL divergence.
3. CausalLatentTransformer (Main Body): Nanochat GPT-style causal Transformer
   carrying the bulk of the model parameters. Takes (z_t, a_t) causally over the
   entire context and predicts the next word latent z_hat_{t+1} via MSE loss.
   Supports differentiable functional KV-cache rollouts for latent planning.
4. ByteConvDecoder: Fast causal 1D sub-pixel Conv decoder sitting on top of the
   predictor that reconstructs the text byte sequence.
5. SIGReg (arXiv:2511.08544, LeJEPA): Sketched Isotropic Gaussian Regularizer
   using the Epps-Pulley univariate characteristic function test over random
   hypersphere projections on the encoder representations to prevent collapse.
"""

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

from nanochat.common import COMPUTE_DTYPE, is_ddp_initialized, print0
from nanochat.flash_attention import flash_attn, _sdpa_attention
from nanochat.gpt import Linear, apply_rotary_emb, norm
from nanochat.optim import MuonAdamW
from nanochat.byte_dataloader import BYTE_VOCAB_SIZE


@dataclass
class WorldModelConfig:
    # Byte & encoder/decoder geometry
    byte_vocab_size: int = BYTE_VOCAB_SIZE
    encoder_strides: tuple[int, ...] = (2, 2, 2)  # product = 8 bytes per word-level step
    max_word_len: int = 512                        # context length in word-level latents
    latent_dim: Optional[int] = None               # defaults to n_embd (encoder widens up to Transformer width)
    action_dim: int = 32                           # latent action dim between consecutive words
    enc_base_dim: Optional[int] = None             # starting byte-level conv width (auto = ~n_embd // 4)
    idm_hidden: Optional[int] = None               # action encoder MLP hidden dim (auto = ~n_embd // 2)

    # Main Transformer body (carries the bulk of the parameters)
    n_layer: int = 12
    n_head: int = 6
    n_kv_head: int = 6
    n_embd: int = 768
    window_pattern: str = "SSSL"

    # Loss & regularization hyperparameters
    pred_weight: float = 1.0
    # SIGReg (LeJEPA, arXiv:2511.08544): 1024 slices, 17 knots on [0, 3.0], lambda=0.05
    # Grouping into fixed-size groups of ~256 samples keeps Epps-Pulley in LeJEPA's exact
    # B=256 sweet spot regardless of per-device batch size B or sequence length T.
    # When use_sigreg=False (--no-sigreg), SIGReg is disabled, encoder outputs are unit-RMS
    # normalized, and predictor/MSE detach z_curr & z_next so MSE cannot collapse the encoder.
    use_sigreg: bool = True
    sigreg_weight: float = 0.05
    sigreg_num_slices: int = 1024
    sigreg_num_knots: int = 17
    sigreg_t_max: float = 3.0
    sigreg_group_size: int = 256
    sigreg_slice_chunk: int = 128
    # Action KL divergence with free bits
    kl_weight: float = 1e-3
    kl_free_bits: float = 0.1
    # Decoder reconstruction loss: decoder sits on top of predictor ([z_0, z_pred])
    # and also shares direct encoder reconstruction (enc_recon_weight * CE(decoder(z), bytes))
    # so every word latent z_t is grounded in its bytes and cannot collapse.
    recon_weight: float = 1.0
    enc_recon_weight: float = 0.5
    recon_trunk_scale: float = 0.05  # gradient scale from predictor-decoder CE into predictor/encoder (0.0 = detached)

    def __post_init__(self):
        align = 64 if self.n_embd >= 256 else 32
        if self.latent_dim is None or self.latent_dim <= 0:
            self.latent_dim = self.n_embd
        if self.enc_base_dim is None or self.enc_base_dim <= 0:
            self.enc_base_dim = min(self.n_embd, max(align, ((self.n_embd // 4) // align) * align))
        if self.idm_hidden is None or self.idm_hidden <= 0:
            self.idm_hidden = min(512, max(128, ((self.n_embd // 2) // align) * align))

    @property
    def total_stride(self) -> int:
        s = 1
        for st in self.encoder_strides:
            s *= int(st)
        return s

    @property
    def max_byte_len(self) -> int:
        return self.max_word_len * self.total_stride

    @property
    def encoder_channels(self) -> tuple[int, ...]:
        """
        Gradually increasing channel widths from byte level up to the Transformer width `n_embd`.
        Returns (c_0, c_1, ..., c_M) with len == len(encoder_strides) + 1 and c_M == n_embd.
        All widths are aligned to 64 (or 32 for tiny models) for Tensor Cores & multi-GPU ZeRO-2.
        """
        num_stages = len(self.encoder_strides)
        align = 64 if self.n_embd >= 256 else 32
        c_start = min(self.n_embd, max(align, int(self.enc_base_dim)))
        channels = []
        for i in range(num_stages):
            frac = i / num_stages
            w = c_start + (self.n_embd - c_start) * frac
            w_aligned = min(self.n_embd, max(align, int(round(w / align)) * align))
            if channels and w_aligned < channels[-1]:
                w_aligned = channels[-1]
            channels.append(w_aligned)
        channels.append(self.n_embd)
        return tuple(channels)


# -----------------------------------------------------------------------------
# Fast dtype-aware causal 1D convolutions (compatible with nanochat COMPUTE_DTYPE)

def channel_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Fast parameter-free RMSNorm over channel dim=1 for (B, C, L) tensors."""
    return x * torch.rsqrt(x.float().pow(2).mean(dim=1, keepdim=True) + eps).to(x.dtype)


class Conv1d(nn.Conv1d):
    """nn.Conv1d that casts fp32 master weights to activation dtype in forward."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.to(dtype=x.dtype)
        b = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.conv1d(x, w, b, self.stride, self.padding, self.dilation, self.groups)


class CausalConv1d(nn.Module):
    """
    Strictly causal 1D convolution with exact stride-aligned length downsampling.

    For kernel_size k, stride s, dilation d:
      eff_k = (k - 1) * d + 1
      pad_left = eff_k - s  (requires eff_k >= s)
    Output at position t depends ONLY on input positions <= t * s + (s - 1),
    and for input length L divisible by s, output length is exactly L // s.
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = False,
    ):
        super().__init__()
        eff_k = (kernel_size - 1) * dilation + 1
        assert eff_k >= stride, f"Effective kernel ({eff_k}) must be >= stride ({stride}) for causal alignment"
        self.pad_left = eff_k - stride
        self.conv = Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad_left > 0:
            x = F.pad(x, (self.pad_left, 0))
        return self.conv(x)


class CausalConvBlock(nn.Module):
    """
    Fast ConvNeXt-style causal 1D residual block:
      depthwise CausalConv1d (groups=C) -> channel RMSNorm -> 1x1 expand -> ReLU^2 -> 1x1 project.
    Uses pure forward Conv1d kernels with minimal parameters and high throughput.
    """
    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, expansion: int = 2):
        super().__init__()
        hidden = channels * expansion
        self.dw = CausalConv1d(
            channels, channels, kernel_size=kernel_size, stride=1, dilation=dilation, groups=channels, bias=False
        )
        self.pw1 = Conv1d(channels, hidden, kernel_size=1, bias=False)
        self.pw2 = Conv1d(hidden, channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw(x)
        h = channel_rms_norm(h)
        h = self.pw1(h)
        h = F.relu(h).square()
        h = self.pw2(h)
        return x + h


# -----------------------------------------------------------------------------
# Module 1: Causal 1D-Conv Byte Encoder

class ByteConvEncoder(nn.Module):
    """
    Compresses raw UTF-8 byte sequences into semantic word-level latents via
    causal stacked small-stride 1D convolutions that gradually grow both the
    receptive field and channel width up to the main Transformer width (`n_embd`).

    Each downsampling stage pairs a strictly-causal Space-to-Depth 1x1 residual
    shortcut (preserving exact byte-order information and creating a clean gradient
    highway) with a depthwise-separable causal strided conv + ConvNeXt-style 1D block.
    """
    def __init__(self, config: WorldModelConfig, padded_vocab_size: int):
        super().__init__()
        self.config = config
        self.total_stride = config.total_stride
        self.channels = config.encoder_channels  # (c_0, c_1, ..., n_embd)

        c0 = self.channels[0]
        self.byte_emb = nn.Embedding(padded_vocab_size, c0)
        self.stem = CausalConv1d(c0, c0, kernel_size=3, stride=1, groups=c0, bias=False)

        stages = []
        for i, s in enumerate(config.encoder_strides):
            s = int(s)
            c_in = self.channels[i]
            c_out = self.channels[i + 1]
            # Kernel >= 2*s gives smooth overlapping causal windows with exact L // s downsampling
            k = max(3, 2 * s)
            stages.append(nn.ModuleDict({
                "skip": Conv1d(c_in * s, c_out, kernel_size=1, bias=False),
                "dw_down": CausalConv1d(c_in, c_in, kernel_size=k, stride=s, groups=c_in, bias=False),
                "pw_down": Conv1d(c_in, c_out, kernel_size=1, bias=False),
                "block": CausalConvBlock(c_out, kernel_size=3, expansion=1),
            }))
        self.enc_strides = tuple(int(s) for s in config.encoder_strides)
        self.stages = nn.ModuleList(stages)
        # No normalization after out_proj when SIGReg is active so SIGReg shapes z to N(0, I)
        self.out_proj = Conv1d(self.channels[-1], config.latent_dim, kernel_size=1, bias=False)

    def forward(self, byte_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            byte_ids: LongTensor of shape (B, L) where L is divisible by total_stride.
        Returns:
            z: Tensor of shape (B, L // total_stride, latent_dim) in COMPUTE_DTYPE.
        """
        B, L = byte_ids.shape
        assert L % self.total_stride == 0, f"Byte length {L} must be divisible by total_stride {self.total_stride}"
        x = self.byte_emb(byte_ids).to(COMPUTE_DTYPE)  # (B, L, c_0)
        x = x.transpose(1, 2).contiguous()             # (B, c_0, L)
        x = x + F.silu(channel_rms_norm(self.stem(x)))
        for i, (stage, s) in enumerate(zip(self.stages, self.enc_strides)):
            c_in = self.channels[i]
            t_out = x.size(2) // s
            # Exact causal space-to-depth skip: groups the s bytes belonging to position t_out
            x_s2d = x.view(B, c_in, t_out, s).permute(0, 1, 3, 2).reshape(B, c_in * s, t_out)
            x = stage["skip"](x_s2d) + F.silu(channel_rms_norm(stage["pw_down"](stage["dw_down"](x))))
            x = stage["block"](x)
        z = self.out_proj(x).transpose(1, 2).contiguous()  # (B, T, latent_dim)
        # When SIGReg is disabled (--no-sigreg), nothing else bounds the scale of z,
        # which causes ||z|| drift -> quadratic MSE & KL explosion. Unit-RMS norm
        # locks z_std ≈ 1.0 across both training and planning.
        if not self.config.use_sigreg:
            z = norm(z)
        return z


# -----------------------------------------------------------------------------
# Action Encoder (Inverse Dynamics Model)

class ActionEncoder(nn.Module):
    """
    Takes two consecutive detached word latents (sg(z_t), sg(z_{t+1})) and
    outputs a Gaussian action distribution N(mu, std^2) with free-bits KL divergence.
    """
    def __init__(self, config: WorldModelConfig):
        super().__init__()
        self.latent_dim = config.latent_dim
        self.action_dim = config.action_dim
        self.free_bits = config.kl_free_bits
        hidden = config.idm_hidden

        self.fc1 = Linear(2 * config.latent_dim, hidden, bias=False)
        self.fc2 = Linear(hidden, hidden, bias=False)
        self.mu_head = Linear(hidden, config.action_dim, bias=False)
        self.logstd_head = Linear(hidden, config.action_dim, bias=False)

    def _encode_params(self, z_curr: torch.Tensor, z_next: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Explicitly detach both consecutive words as required
        pair = torch.cat([z_curr.detach(), z_next.detach()], dim=-1)
        h = F.silu(norm(self.fc1(pair)))
        h = F.silu(norm(self.fc2(h)))
        mu = self.mu_head(h)
        logstd = self.logstd_head(h).clamp(-6.0, 2.0)
        return mu, logstd

    def encode_mean(self, z_curr: torch.Tensor, z_next: torch.Tensor) -> torch.Tensor:
        """Deterministic posterior mean action (used for context prefill during planning)."""
        mu, _ = self._encode_params(z_curr, z_next)
        return mu

    def forward(
        self,
        z_curr: torch.Tensor,
        z_next: torch.Tensor,
        sample: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logstd = self._encode_params(z_curr, z_next)
        # Compute KL and reparameterization stably in fp32
        mu32 = mu.float()
        logstd32 = logstd.float()
        std32 = torch.exp(logstd32)
        if sample:
            action32 = mu32 + std32 * torch.randn_like(mu32)
        else:
            action32 = mu32
        action = action32.to(mu.dtype)

        # KL(N(mu, std^2) || N(0, I)) per dimension
        kl_per_dim = 0.5 * (mu32.square() + std32.square() - 1.0 - 2.0 * logstd32)
        # Free bits per action dimension, summed across action_dim -> total nats per step
        kl_loss = kl_per_dim.clamp(min=self.free_bits).sum(dim=-1).mean()
        kl_raw = kl_per_dim.sum(dim=-1).mean()
        return action, kl_loss, kl_raw, mu32, std32


# -----------------------------------------------------------------------------
# SIGReg Regularizer (LeJEPA, arXiv:2511.08544)

class SIGReg(nn.Module):
    """
    Sketched Isotropic Gaussian Regularization (LeJEPA, Balestriero & LeCun, arXiv:2511.08544).

    Projects embeddings onto M random unit directions on S^(D-1) and evaluates
    the Epps-Pulley characteristic function goodness-of-fit test against N(0, 1)
    via trapezoidal quadrature over [0, t_max] (doubled by even symmetry to [-t_max, t_max]).
    """
    def __init__(
        self,
        num_slices: int = 1024,
        num_knots: int = 17,
        t_max: float = 3.0,
        group_size: int = 256,
        slice_chunk: int = 128,
    ):
        super().__init__()
        self.num_slices = num_slices
        self.num_knots = num_knots
        self.t_max = t_max
        self.group_size = group_size
        self.slice_chunk = slice_chunk

        t_knots, weights, phi_0 = self._build_quadrature(num_knots, t_max, device=torch.device("cpu"))
        self.register_buffer("t_knots", t_knots, persistent=False)
        self.register_buffer("weights", weights, persistent=False)
        self.register_buffer("phi_0", phi_0, persistent=False)

    @staticmethod
    def _build_quadrature(num_knots: int, t_max: float, device: torch.device):
        t_knots = torch.linspace(0.0, t_max, num_knots, dtype=torch.float32, device=device)
        dt = t_max / max(num_knots - 1, 1)
        # Trapezoidal rule on [0, t_max], doubled for symmetric [-t_max, t_max]
        # Note: t=0 gets weight dt (not 2*dt) and t=t_max gets dt, interior gets 2*dt.
        weights = torch.full((num_knots,), dt, dtype=torch.float32, device=device)
        weights[0] *= 0.5
        weights[-1] *= 0.5
        phi_0 = torch.exp(-0.5 * t_knots.square())
        weights = 2.0 * weights * phi_0
        return t_knots, weights, phi_0

    def reset_buffers(self, device: torch.device):
        t_knots, weights, phi_0 = self._build_quadrature(self.num_knots, self.t_max, device=device)
        self.t_knots = t_knots
        self.weights = weights
        self.phi_0 = phi_0

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Fixed-group SIGReg matching LeJEPA's `(*, N, D)` regime (N ≈ group_size = 256):
        - For sequence inputs z of shape (B, T, D), organizes tokens along (T, B, D) into
          groups of size `N = min(B*T, max(B, group_size))` so Epps-Pulley has enough
          samples per group to make collapse strictly unprofitable (`lambda * N * 0.44 > 1`)
          while remaining completely invariant to sequence length T.
        - For 2D inputs (N, D), evaluates directly over N samples.

        Returns:
            Scalar fp32 Epps-Pulley SIGReg statistic (unweighted by lambda).
        """
        D = z.size(-1)
        if z.ndim == 3:
            B, T, _ = z.shape
            total_n = B * T
            g_n = min(total_n, max(B, self.group_size))
            num_g = max(1, total_n // g_n)
            use_n = num_g * g_n
            # Transpose to (T, B, D) first so each group mixes across all B sequences cleanly
            x = z.transpose(0, 1).reshape(total_n, D)[:use_n].reshape(num_g, g_n, D).float()
        else:
            x = z.reshape(1, -1, D).float()

        T_groups, N, _ = x.shape
        device = x.device

        # Sample random unit projection directions on S^(D-1)
        A = torch.randn(D, self.num_slices, device=device, dtype=torch.float32)
        if is_ddp_initialized():
            dist.broadcast(A, src=0)
        A = F.normalize(A, dim=0, eps=1e-8)

        use_ddp = is_ddp_initialized()
        world_size = dist.get_world_size() if use_ddp else 1
        N_eff = float(N * world_size)

        total_stat = torch.zeros((), device=device, dtype=torch.float32)
        chunk = max(1, self.slice_chunk)
        for start in range(0, self.num_slices, chunk):
            end = min(start + chunk, self.num_slices)
            proj = x @ A[:, start:end]             # (T_groups, N, M_c)
            arg = proj.unsqueeze(-1) * self.t_knots  # (T_groups, N, M_c, K)
            phi_cos = arg.cos().mean(dim=1)        # (T_groups, M_c, K)
            phi_sin = arg.sin().mean(dim=1)        # (T_groups, M_c, K)
            if use_ddp:
                import torch.distributed.nn.functional as dist_fn
                phi_cos = dist_fn.all_reduce(phi_cos, op=dist.ReduceOp.SUM) / world_size
                phi_sin = dist_fn.all_reduce(phi_sin, op=dist.ReduceOp.SUM) / world_size
            diff_sq = (phi_cos - self.phi_0).square() + phi_sin.square()
            slice_stats = N_eff * (diff_sq @ self.weights)  # (T_groups, M_c)
            total_stat = total_stat + slice_stats.sum()

        return total_stat / (T_groups * self.num_slices)


# -----------------------------------------------------------------------------
# Module 2: Main Transformer Body (Causal World-Model Predictor)

class WorldCausalSelfAttention(nn.Module):
    """
    Nanochat-style Causal Self-Attention (RoPE, QK-norm, GQA, FA3/SDPA)
    supporting both training and differentiable functional KV-cache rollouts.
    """
    def __init__(self, config: WorldModelConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0

        self.c_q = Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = Linear(self.n_embd, self.n_embd, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos_sin: tuple[torch.Tensor, torch.Tensor],
        window_size: tuple[int, int],
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
        B, T, _ = x.size()
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)

        cos, sin = cos_sin
        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)
        q = norm(q) * 1.2
        k = norm(k) * 1.2

        if past_kv is not None:
            k_full = torch.cat([past_kv[0], k], dim=1)
            v_full = torch.cat([past_kv[1], v], dim=1)
        else:
            k_full = k
            v_full = v

        new_kv = (k_full, v_full) if use_cache else None

        if past_kv is None:
            y = flash_attn.flash_attn_func(q, k_full, v_full, causal=True, window_size=window_size)
        else:
            # Differentiable SDPA path for functional KV-cache rollouts during planning
            q_sdpa = q.transpose(1, 2)
            k_sdpa = k_full.transpose(1, 2)
            v_sdpa = v_full.transpose(1, 2)
            enable_gqa = q_sdpa.size(1) != k_sdpa.size(1)
            y = _sdpa_attention(q_sdpa, k_sdpa, v_sdpa, window_size, enable_gqa).transpose(1, 2)

        y = y.contiguous().view(B, T, self.n_embd)
        y = self.c_proj(y)
        return y, new_kv


class WorldMLP(nn.Module):
    """Nanochat ReLU^2 MLP."""
    def __init__(self, config: WorldModelConfig):
        super().__init__()
        self.c_fc = Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.relu(self.c_fc(x)).square())


class AdaLN(nn.Module):
    """
    DiT-style Adaptive RMSNorm modulation conditioned on the latent action a_t.
    Produces (shift_attn, scale_attn, gate_attn, shift_mlp, scale_mlp, gate_mlp).
    """
    def __init__(self, action_dim: int, n_embd: int):
        super().__init__()
        self.proj = Linear(action_dim, 6 * n_embd, bias=False)

    def forward(self, action: torch.Tensor):
        return self.proj(action).chunk(6, dim=-1)


class WorldBlock(nn.Module):
    def __init__(self, config: WorldModelConfig, layer_idx: int):
        super().__init__()
        self.attn = WorldCausalSelfAttention(config, layer_idx)
        self.mlp = WorldMLP(config)
        self.ada = AdaLN(config.action_dim, config.n_embd)

    def forward(self, x, action, cos_sin, window_size, past_kv=None, use_cache=False):
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.ada(action)
        h_a = norm(x) * (1.0 + scale_a) + shift_a
        attn_out, new_kv = self.attn(h_a, cos_sin, window_size, past_kv=past_kv, use_cache=use_cache)
        x = x + (1.0 + gate_a) * attn_out
        h_m = norm(x) * (1.0 + scale_m) + shift_m
        x = x + (1.0 + gate_m) * self.mlp(h_m)
        return x, new_kv


class CausalLatentTransformer(nn.Module):
    """
    Main Transformer body carrying the bulk of model parameters.
    Takes current word latent z_t and conditions every block (plus final norm)
    on the latent action a_t via Adaptive Layer Norm (AdaLN) to predict z_hat_{t+1}.
    """
    def __init__(self, config: WorldModelConfig):
        super().__init__()
        self.config = config
        self.window_sizes = self._compute_window_sizes(config)

        self.in_proj = Linear(config.latent_dim, config.n_embd, bias=False)
        self.blocks = nn.ModuleList([WorldBlock(config, i) for i in range(config.n_layer)])
        self.final_ada = Linear(config.action_dim, 2 * config.n_embd, bias=False)
        self.pred_head = Linear(config.n_embd, config.latent_dim, bias=False)

        # Nanochat per-layer residual scalars & mid-layer backout
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))
        self.backout_lambda = nn.Parameter(0.2 * torch.ones(1))

        self.rotary_seq_len = config.max_word_len * 4
        head_dim = config.n_embd // config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @staticmethod
    def _compute_window_sizes(config: WorldModelConfig):
        pattern = config.window_pattern.upper()
        assert all(c in "SL" for c in pattern), f"Invalid window_pattern: {pattern}. Use only S and L."
        long_window = config.max_word_len
        short_window = max(64, -(-long_window // 4 // 64) * 64)
        char_to_window = {"L": (long_window, 0), "S": (short_window, 0)}
        window_sizes = [char_to_window[pattern[i % len(pattern)]] for i in range(config.n_layer)]
        window_sizes[-1] = (long_window, 0)
        return window_sizes

    def _precompute_rotary_embeddings(self, seq_len: int, head_dim: int, base: float = 100000.0, device=None):
        if device is None:
            device = self.in_proj.weight.device
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        cos = freqs.cos().to(COMPUTE_DTYPE)[None, :, None, :]
        sin = freqs.sin().to(COMPUTE_DTYPE)[None, :, None, :]
        return cos, sin

    def forward(
        self,
        z_in: torch.Tensor,
        a_in: torch.Tensor,
        past_kv: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
    ):
        B, T, _ = z_in.shape
        T0 = 0 if past_kv is None else past_kv[0][0].size(1)
        assert T0 + T <= self.cos.size(1), f"Sequence length {T0 + T} exceeds rotary cache {self.cos.size(1)}"
        cos_sin = (self.cos[:, T0:T0 + T], self.sin[:, T0:T0 + T])

        a = a_in.to(COMPUTE_DTYPE)
        x = self.in_proj(z_in.to(COMPUTE_DTYPE))
        x = norm(x)
        x0 = x

        backout_layer = self.config.n_layer // 2
        x_backout = None
        new_kv = [] if use_cache else None

        for i, block in enumerate(self.blocks):
            x = self.resid_lambdas[i].to(x.dtype) * x + self.x0_lambdas[i].to(x.dtype) * x0
            layer_past = None if past_kv is None else past_kv[i]
            x, layer_kv = block(x, a, cos_sin, self.window_sizes[i], past_kv=layer_past, use_cache=use_cache)
            if use_cache:
                new_kv.append(layer_kv)
            if i == backout_layer:
                x_backout = x

        if x_backout is not None:
            x = x - self.backout_lambda.to(x.dtype) * x_backout
        shift_f, scale_f = self.final_ada(a).chunk(2, dim=-1)
        x = norm(x) * (1.0 + scale_f) + shift_f
        z_pred = self.pred_head(x)

        if use_cache:
            return z_pred, new_kv
        return z_pred


# -----------------------------------------------------------------------------
# Module 3: Fast Causal 1D-Conv Byte Decoder

class ByteConvDecoder(nn.Module):
    """
    Fast causal 1D sub-pixel Conv decoder sitting on top of the predictor.
    Symmetrically narrows channel width from the Transformer width (`n_embd`) down
    to byte level using pure forward depthwise-separable Conv1d + causal Depth-to-Space
    1x1 residual shortcuts (no ConvTranspose1d artifacts, clean gradient highway).
    """
    def __init__(self, config: WorldModelConfig, padded_vocab_size: int):
        super().__init__()
        self.config = config
        self.total_stride = config.total_stride
        self.byte_vocab_size = config.byte_vocab_size
        self.channels = tuple(reversed(config.encoder_channels))  # (n_embd, ..., c_1, c_0)
        self.up_strides = tuple(int(s) for s in reversed(config.encoder_strides))

        c_top = self.channels[0]
        self.in_proj = Conv1d(config.latent_dim, c_top, kernel_size=1, bias=False)
        self.in_block = CausalConvBlock(c_top, kernel_size=3, expansion=1)

        stages = []
        for i, s in enumerate(self.up_strides):
            c_in = self.channels[i]
            c_out = self.channels[i + 1]
            stages.append(nn.ModuleDict({
                "skip": Conv1d(c_in, c_out * s, kernel_size=1, bias=False),
                "dw_up": CausalConv1d(c_in, c_in, kernel_size=3, stride=1, groups=c_in, bias=False),
                "pw_up": Conv1d(c_in, c_out * s, kernel_size=1, bias=False),
                "block": CausalConvBlock(c_out, kernel_size=3, expansion=1),
            }))
        self.stages = nn.ModuleList(stages)
        self.byte_head = Conv1d(self.channels[-1], padded_vocab_size, kernel_size=1, bias=False)

    def forward(self, z_seq: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_seq: Tensor of shape (B, T, latent_dim).
        Returns:
            logits: Float32 tensor of shape (B, T * total_stride, byte_vocab_size).
        """
        B, T, _ = z_seq.shape
        x = self.in_proj(z_seq.to(COMPUTE_DTYPE).transpose(1, 2).contiguous())  # (B, c_top, T)
        x = self.in_block(x)

        for i, (stage, s) in enumerate(zip(self.stages, self.up_strides)):
            c_out = self.channels[i + 1]
            t_cur = x.size(2)
            u = stage["skip"](x) + F.silu(channel_rms_norm(stage["pw_up"](stage["dw_up"](x))))
            x = u.view(B, c_out, s, t_cur).permute(0, 1, 3, 2).reshape(B, c_out, t_cur * s)
            x = stage["block"](x)

        logits = self.byte_head(x).transpose(1, 2).contiguous()   # (B, L, padded_vocab)
        logits = logits[..., :self.byte_vocab_size].float()
        # Softcap logits as in nanochat GPT for numerical stability
        softcap = 15.0
        logits = softcap * torch.tanh(logits / softcap)
        return logits


# -----------------------------------------------------------------------------
# Full Byte World Model

class ByteWorldModel(nn.Module):
    """
    Complete byte-level latent-action world model:
      ByteConvEncoder -> ActionEncoder (detached pairs) + CausalLatentTransformer -> ByteConvDecoder
    with MSE prediction loss, SIGReg anti-collapse regularization, free-bits KL, and byte reconstruction CE.
    """
    def __init__(self, config: WorldModelConfig, pad_vocab_size_to: int = 64):
        super().__init__()
        self.config = config
        padded_vocab = ((config.byte_vocab_size + pad_vocab_size_to - 1) // pad_vocab_size_to) * pad_vocab_size_to
        self.padded_vocab_size = padded_vocab

        self.encoder = ByteConvEncoder(config, padded_vocab)
        self.action_encoder = ActionEncoder(config)
        self.predictor = CausalLatentTransformer(config)
        self.decoder = ByteConvDecoder(config, padded_vocab)
        self.sigreg = SIGReg(
            num_slices=config.sigreg_num_slices,
            num_knots=config.sigreg_num_knots,
            t_max=config.sigreg_t_max,
            group_size=config.sigreg_group_size,
            slice_chunk=config.sigreg_slice_chunk,
        )

    @torch.no_grad()
    def init_weights(self):
        """Initialize all weights and non-persistent buffers (safe after meta-device to_empty)."""
        # 1. Encoder
        nn.init.normal_(self.encoder.byte_emb.weight, mean=0.0, std=0.5)
        self._init_conv_module(self.encoder)
        for stage in self.encoder.stages:
            nn.init.kaiming_normal_(stage["skip"].weight, nonlinearity="linear")
        # Scale encoder out_proj so initial z has unit-ish variance matching SIGReg target N(0, I)
        nn.init.normal_(self.encoder.out_proj.weight, mean=0.0, std=(2.0 * self.encoder.channels[-1]) ** -0.5)

        # 2. Action Encoder (IDM)
        s_idm = (3.0 ** 0.5) * (self.config.idm_hidden ** -0.5)
        nn.init.uniform_(self.action_encoder.fc1.weight, -s_idm, s_idm)
        nn.init.uniform_(self.action_encoder.fc2.weight, -s_idm, s_idm)
        nn.init.normal_(self.action_encoder.mu_head.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.action_encoder.logstd_head.weight, mean=0.0, std=0.02)

        # 3. Main Transformer Body (nanochat GPT init scheme)
        n_embd = self.config.n_embd
        s = (3.0 ** 0.5) * (n_embd ** -0.5)
        nn.init.uniform_(self.predictor.in_proj.weight, -s, s)
        nn.init.normal_(self.predictor.pred_head.weight, mean=0.0, std=0.02)

        for block in self.predictor.blocks:
            nn.init.uniform_(block.attn.c_q.weight, -s, s)
            nn.init.uniform_(block.attn.c_k.weight, -s, s)
            nn.init.uniform_(block.attn.c_v.weight, -s, s)
            nn.init.zeros_(block.attn.c_proj.weight)
            nn.init.uniform_(block.mlp.c_fc.weight, -s * 0.4, s * 0.4)
            nn.init.zeros_(block.mlp.c_proj.weight)
            # Near-zero AdaLN init: starts near identity (1 + scale ≈ 1, shift ≈ 0, 1 + gate ≈ 1)
            # while providing non-zero gradients to ActionEncoder from step 0.
            nn.init.normal_(block.ada.proj.weight, mean=0.0, std=1e-3)
        nn.init.normal_(self.predictor.final_ada.weight, mean=0.0, std=1e-3)

        n_layer = self.config.n_layer
        for i in range(n_layer):
            self.predictor.resid_lambdas.data[i] = 1.15 - (0.10 * i / max(n_layer - 1, 1))
            self.predictor.x0_lambdas.data[i] = 0.20 - (0.15 * i / max(n_layer - 1, 1))
        nn.init.constant_(self.predictor.backout_lambda, 0.2)

        device = self.predictor.in_proj.weight.device
        head_dim = self.config.n_embd // self.config.n_head
        cos, sin = self.predictor._precompute_rotary_embeddings(
            self.predictor.rotary_seq_len, head_dim, device=device
        )
        self.predictor.cos = cos
        self.predictor.sin = sin

        # 4. Decoder
        self._init_conv_module(self.decoder)
        nn.init.kaiming_normal_(self.decoder.in_proj.weight, nonlinearity="linear")
        for stage in self.decoder.stages:
            nn.init.kaiming_normal_(stage["skip"].weight, nonlinearity="linear")
        # Non-tiny head init (0.02 vs 0.001) ensures strong byte-CE gradients flow from step 0
        nn.init.normal_(self.decoder.byte_head.weight, mean=0.0, std=0.02)

        # 5. SIGReg quadrature buffers
        self.sigreg.reset_buffers(device=device)

        # Cast embeddings to COMPUTE_DTYPE (except fp16 where GradScaler expects fp32)
        if COMPUTE_DTYPE != torch.float16:
            self.encoder.byte_emb.to(dtype=COMPUTE_DTYPE)

    @staticmethod
    def _init_conv_module(module: nn.Module):
        for m in module.modules():
            if isinstance(m, Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for m in module.modules():
            if isinstance(m, CausalConvBlock):
                nn.init.kaiming_normal_(m.dw.conv.weight, nonlinearity="linear")
                nn.init.kaiming_normal_(m.pw1.weight, nonlinearity="relu")
                nn.init.zeros_(m.pw2.weight)  # residual identity at init

    def get_device(self) -> torch.device:
        return self.predictor.in_proj.weight.device

    def num_scaling_params(self) -> dict[str, int]:
        encoder_params = sum(p.numel() for p in self.encoder.parameters())
        action_params = sum(p.numel() for p in self.action_encoder.parameters())
        transformer_matrices = sum(
            p.numel()
            for block in self.predictor.blocks
            for p in (*block.attn.parameters(), *block.mlp.parameters())
        )
        transformer_ada = (
            sum(p.numel() for block in self.predictor.blocks for p in block.ada.parameters())
            + sum(p.numel() for p in self.predictor.final_ada.parameters())
        )
        transformer_io = (
            sum(p.numel() for p in self.predictor.in_proj.parameters())
            + sum(p.numel() for p in self.predictor.pred_head.parameters())
        )
        transformer_scalars = (
            self.predictor.resid_lambdas.numel()
            + self.predictor.x0_lambdas.numel()
            + self.predictor.backout_lambda.numel()
        )
        transformer_total = transformer_matrices + transformer_ada + transformer_io + transformer_scalars
        decoder_params = sum(p.numel() for p in self.decoder.parameters())
        total = encoder_params + action_params + transformer_total + decoder_params
        assert total == sum(p.numel() for p in self.parameters()), "Parameter count mismatch"
        return {
            "encoder": encoder_params,
            "action_encoder": action_params,
            "transformer_matrices": transformer_matrices,
            "transformer_ada": transformer_ada,
            "transformer_io": transformer_io,
            "transformer_scalars": transformer_scalars,
            "transformer_total": transformer_total,
            "decoder": decoder_params,
            "total": total,
        }

    def estimate_flops_per_word(self) -> float:
        """Approximate training FLOPs (fwd+bwd) per word-level step in the main Transformer."""
        h = self.config.n_head
        q = self.config.n_embd // self.config.n_head
        t = self.config.max_word_len
        attn_flops = 0
        for window, _ in self.predictor.window_sizes:
            eff_seq = t if window < 0 else min(window, t)
            attn_flops += 12 * h * q * eff_seq
        matmul_params = sum(m.weight.numel() for m in self.predictor.modules() if isinstance(m, Linear))
        return float(6 * matmul_params + attn_flops)

    def setup_optimizer(
        self,
        matrix_lr: float = 0.02,
        conv_lr: float = 0.001,
        head_lr: float = 0.004,
        scalar_lr: float = 0.5,
        weight_decay: float = 0.01,
    ) -> MuonAdamW:
        """
        Configure nanochat's MuonAdamW optimizer:
        - Main Transformer 2D block weights -> Muon (grouped by exact shape)
        - Encoder, ActionEncoder, Decoder, I/O projections, and scalars -> AdamW
        """
        model_dim = self.config.n_embd
        dmodel_lr_scale = (model_dim / 768) ** -0.5
        print0(f"Scaling AdamW LRs by (d_model/768)^-0.5 = {dmodel_lr_scale:.6f}")

        matrix_params = [
            p
            for block in self.predictor.blocks
            for p in (*block.attn.parameters(), *block.mlp.parameters())
        ]
        ada_params = [
            p for block in self.predictor.blocks for p in block.ada.parameters()
        ] + list(self.predictor.final_ada.parameters())
        io_params = list(self.predictor.in_proj.parameters()) + list(self.predictor.pred_head.parameters())
        resid_params = [self.predictor.resid_lambdas]
        x0_params = [self.predictor.x0_lambdas]
        backout_params = [self.predictor.backout_lambda]
        encoder_params = list(self.encoder.parameters())
        action_params = list(self.action_encoder.parameters())
        decoder_params = list(self.decoder.parameters())

        total_grouped = (
            len(matrix_params) + len(ada_params) + len(io_params) + len(resid_params) + len(x0_params)
            + len(backout_params) + len(encoder_params) + len(action_params) + len(decoder_params)
        )
        assert total_grouped == len(list(self.parameters())), "Optimizer parameter grouping mismatch"

        param_groups = [
            dict(kind="adamw", params=encoder_params, lr=conv_lr * dmodel_lr_scale, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.01),
            dict(kind="adamw", params=action_params, lr=conv_lr * dmodel_lr_scale, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.01),
            dict(kind="adamw", params=decoder_params, lr=conv_lr * dmodel_lr_scale, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.01),
            dict(kind="adamw", params=ada_params, lr=head_lr * dmodel_lr_scale, betas=(0.8, 0.96), eps=1e-10, weight_decay=0.01),
            dict(kind="adamw", params=io_params, lr=head_lr * dmodel_lr_scale, betas=(0.8, 0.96), eps=1e-10, weight_decay=0.01),
            dict(kind="adamw", params=resid_params, lr=scalar_lr * 0.01, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.05),
            dict(kind="adamw", params=x0_params, lr=scalar_lr, betas=(0.96, 0.95), eps=1e-10, weight_decay=0.0),
            dict(kind="adamw", params=backout_params, lr=0.2, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0),
        ]

        # Muon groups for 2D Transformer block weights (stacked by identical shape)
        for shape in sorted({p.shape for p in matrix_params}):
            group_params = [p for p in matrix_params if p.shape == shape]
            param_groups.append(dict(
                kind="muon",
                params=group_params,
                lr=matrix_lr,
                momentum=0.95,
                ns_steps=5,
                beta2=0.9,
                weight_decay=weight_decay,
            ))

        # MuonAdamW uses @torch.compile(dynamic=False, fullgraph=True) on adamw_step_fused.
        # Because the byte encoder, action encoder, AdaLN, and decoder introduce >8 distinct
        # AdamW parameter shapes, raise Dynamo's recompile/cache limit so every shape caches cleanly.
        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
            torch._dynamo.config.recompile_limit = max(getattr(torch._dynamo.config, "recompile_limit", 8), 128)
            torch._dynamo.config.cache_size_limit = max(getattr(torch._dynamo.config, "cache_size_limit", 8), 128)

        optimizer = MuonAdamW(param_groups)
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
        return optimizer

    def encode(self, byte_ids: torch.Tensor) -> torch.Tensor:
        return self.encoder(byte_ids)

    def decode(self, z_seq: torch.Tensor) -> torch.Tensor:
        return self.decoder(z_seq)

    def forward(
        self,
        byte_ids: torch.Tensor,
        kl_weight: Optional[float] = None,
        sample_action: bool = True,
        return_outputs: bool = False,
    ):
        """
        Full causal world-model training/evaluation forward pass.

        Args:
            byte_ids: LongTensor (B, L) where L = T * total_stride and T >= 2.
            kl_weight: Optional override for KL loss weight (useful for KL warmup).
            sample_action: Whether to sample reparameterized actions (True in train, False in deterministic eval).
            return_outputs: If True, also include intermediate tensors in the returned dict.

        Returns:
            total_loss: Scalar fp32 loss for backward().
            metrics: Dict of detached scalar loss components and diagnostics.
        """
        cfg = self.config
        eff_kl_weight = cfg.kl_weight if kl_weight is None else float(kl_weight)

        # 1. Encode byte sequence -> word-level latents z: (B, T, D_z)
        z = self.encoder(byte_ids)
        assert z.size(1) >= 2, f"Need at least 2 word steps (got {z.size(1)}); increase byte sequence length."

        # 2. SIGReg on encoder representations (or disabled when --no-sigreg)
        if cfg.use_sigreg and cfg.sigreg_weight > 0.0:
            sigreg_loss = self.sigreg(z)
        else:
            sigreg_loss = torch.zeros((), device=z.device, dtype=torch.float32)

        # 3. Action encoder on consecutive detached word pairs (sg(z_t), sg(z_{t+1}))
        z_curr = z[:, :-1]  # (B, T-1, D_z)
        z_next = z[:, 1:]   # (B, T-1, D_z)
        action, kl_loss, kl_raw, action_mu, action_std = self.action_encoder(
            z_curr, z_next, sample=sample_action
        )

        # 4. Main causal Transformer predicts next word latent z_hat_{t+1} from (z_t, a_t)
        #    When SIGReg is disabled (--no-sigreg), detach both z_curr and z_next from the
        #    MSE path so MSE cannot collapse the encoder to a constant vector.
        z_pred_in = z_curr if cfg.use_sigreg else z_curr.detach()
        z_pred = self.predictor(z_pred_in, action)  # (B, T-1, D_z)

        # 5. MSE prediction loss in fp32
        mse_target = z_next.float() if cfg.use_sigreg else z_next.detach().float()
        pred_loss = F.mse_loss(z_pred.float(), mse_target)

        # 6. Decoder sits on top of the predictor and reconstructs the entire byte sequence:
        #    position 0 uses z_0 (encoder), positions 1..T-1 use z_pred (predictor output).
        z_for_dec = torch.cat([z[:, :1], z_pred], dim=1)  # (B, T, D_z)
        trunk_scale = cfg.recon_trunk_scale
        if trunk_scale <= 0.0:
            z_dec_in = z_for_dec.detach()
        elif trunk_scale >= 1.0:
            z_dec_in = z_for_dec
        else:
            # Decoder gets 1.0x CE gradient; predictor/encoder get trunk_scale x CE gradient
            z_dec_in = z_for_dec.detach() + trunk_scale * (z_for_dec - z_for_dec.detach())

        byte_logits = self.decoder(z_dec_in)  # (B, L, byte_vocab_size)
        recon_loss = F.cross_entropy(
            byte_logits.reshape(-1, cfg.byte_vocab_size),
            byte_ids.reshape(-1),
        )

        # 7. Shared-decoder direct reconstruction on encoder representations z so every
        #    word latent z_t (not only z_0) gets direct byte grounding and never collapses.
        if cfg.enc_recon_weight > 0.0:
            enc_byte_logits = self.decoder(z)
            enc_recon_loss = F.cross_entropy(
                enc_byte_logits.reshape(-1, cfg.byte_vocab_size),
                byte_ids.reshape(-1),
            )
        else:
            enc_recon_loss = torch.zeros((), device=z.device, dtype=torch.float32)

        total_loss = (
            cfg.pred_weight * pred_loss
            + cfg.sigreg_weight * sigreg_loss
            + eff_kl_weight * kl_loss
            + cfg.recon_weight * recon_loss
            + cfg.enc_recon_weight * enc_recon_loss
        )

        metrics = {
            "total_loss": total_loss.detach(),
            "pred_mse": pred_loss.detach(),
            "sigreg": sigreg_loss.detach(),
            "kl_loss": kl_loss.detach(),
            "kl_raw": kl_raw.detach(),
            "recon_ce": recon_loss.detach(),
            "enc_recon_ce": enc_recon_loss.detach(),
            "recon_bpb": (recon_loss / math.log(2.0)).detach(),
            "z_std": z.float().std().detach(),
            "z_bt_std": z.float().std(dim=(0, 1)).mean().detach(),
            "action_std": action_std.mean().detach(),
            "action_norm": action_mu.norm(dim=-1).mean().detach(),
        }
        if return_outputs:
            metrics["z"] = z.detach()
            metrics["z_pred"] = z_pred.detach()
            metrics["byte_logits"] = byte_logits.detach()
        return total_loss, metrics
