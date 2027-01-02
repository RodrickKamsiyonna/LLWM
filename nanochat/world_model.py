"""
Continuous Latent-Space Language World Model (LLWM) built on Nanochat GPT
with Causal Encoder, AdaLN Main Transformer Predictor, LeJEPA SIGReg, and
Causal Decoder Transformer.

Architecture:
1. CausalTextEncoder (~1/8 main Transformer size, e.g. ~100M for an ~800M main
   Transformer via half width & half depth):
   Standard Nanochat causal self-attention Transformer (wte, RoPE, QK-norm, GQA,
   sliding window, ReLU^2 MLP, resid/x0/smear/backout scalars) with an unconstrained
   linear output projection `out_proj` producing continuous contextual latents
   z_t in R^{D_z}.
2. SIGReg (LeJEPA, arXiv:2511.08544):
   Sketched Isotropic Gaussian Regularizer (Epps-Pulley univariate characteristic
   function test over random hypersphere slices) applied directly to the encoder
   representations `z` to enforce isotropic Gaussian geometry N(0, I) and prevent
   representation collapse without stop-gradients on MSE targets.
3. ActionEncoder (Inverse Dynamics Model):
   Takes consecutive detached encoder latents (sg(z_t), sg(z_{t+1})) and outputs
   a Gaussian latent action posterior q(a_t | z_t, z_{t+1}) regularized by
   free-bits KL divergence against N(0, I).
4. CausalLatentTransformer (Main Body, ~8x encoder size):
   Nanochat GPT-style causal Transformer conditioned on the latent action a_t via
   Adaptive Layer Norm (AdaLN) at every block and final norm. Projects z_t into
   main width `n_embd`, runs causal AdaLN blocks, and projects back to `latent_dim`
   to predict the next continuous latent z_hat_{t+1} via MSE loss. Supports
   differentiable functional KV-cache rollouts for latent-action planning.
5. CausalTextDecoder (same size as the encoder, sitting on top of the main Transformer):
   Standard Nanochat causal self-attention Transformer taking the predictor output
   z_hat_{t+1} (or concatenated [z_ctx, z_traj] during planning) and decoding it
   back into BPE token logits via `lm_head` with logit softcapping.

Training Objective (end-to-end):
  L = (1 - lambda_sigreg) * MSE(z_hat_{t+1}, z_{t+1})
      + lambda_sigreg * SIGReg(z)
      + lambda_kl * KL(q(a_t | z_t, z_{t+1}) || N(0, I))
      + lambda_ce * CE(Decoder(z_hat_{t+1}), y)

References:
- Nanochat GPT: https://github.com/karpathy/nanochat
- LeJEPA / SIGReg (Balestriero & LeCun, arXiv:2511.08544): https://github.com/galilai-group/lejepa
"""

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


@dataclass
class WorldModelConfig:
    # Nanochat original BPE token geometry
    sequence_len: int = 1024
    vocab_size: int = 32768

    # Main Nanochat GPT Transformer body (carries bulk of parameters, e.g. ~800M at d26)
    n_layer: int = 12
    n_head: int = 6
    n_kv_head: int = 6
    n_embd: int = 768
    window_pattern: str = "SSSL"

    # Encoder & Decoder Transformer geometry (identical size, auto ~1:8 of main Transformer:
    # half depth and half width -> ~100M when main Transformer is ~800M)
    enc_n_layer: Optional[int] = None
    enc_n_embd: Optional[int] = None
    enc_n_head: Optional[int] = None
    enc_n_kv_head: Optional[int] = None
    latent_dim: Optional[int] = None

    # Latent action (Inverse Dynamics Model) geometry
    action_dim: int = 32
    idm_hidden: Optional[int] = None
    # Fixed posterior std > 0 prevents ActionEncoder from smuggling next-token info in variance
    # (eliminates train/eval sample=True vs sample=False mismatch). Set <= 0 for learned logstd.
    action_fixed_std: float = 0.15
    # Sequence-level action dropout (a_t -> 0) during training so Predictor learns a fluent a=0 prior
    action_dropout: float = 0.25
    # Detached MSE anchor on action-dropped (a=0) sequences keeps z_pred(a=0) aligned to z_next
    # without sending gradients into Encoder/SIGReg (prevents a=0 subspace drift on large models).
    zero_mse_weight: float = 0.0

    # 2-step autoregressive rollout regularization (eliminates multi-step exposure bias / variance collapse)
    rollout_weight: float = 0.5
    rollout_batch_frac: float = 0.25

    # Optional ablation flags
    stop_grad_mse: bool = False
    no_action: bool = False

    # Loss hyperparameters
    # SIGReg (LeJEPA, arXiv:2511.08544): 1024 slices, 17 knots on [0, 3.0], lambda=0.05
    sigreg_weight: float = 0.05
    sigreg_num_slices: int = 1024
    sigreg_num_knots: int = 17
    sigreg_t_max: float = 3.0
    sigreg_group_size: int = 256
    sigreg_slice_chunk: int = 128

    # Action KL divergence (starts at 5e-3)
    kl_weight: float = 5e-3
    kl_free_bits: float = 0.1

    # End-to-end Decoder CE loss on predictor output
    ce_weight: float = 1.0
    logit_softcap: float = 15.0

    def __post_init__(self):
        assert self.n_embd % self.n_head == 0, f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0

        main_head_dim = self.n_embd // self.n_head

        # Auto-size encoder/decoder to ~1/8 of main Transformer (half depth, half width)
        if self.enc_n_layer is None or self.enc_n_layer <= 0:
            self.enc_n_layer = max(1, self.n_layer // 2)

        if self.enc_n_embd is None or self.enc_n_embd <= 0:
            target_dim = max(32, self.n_embd // 2)
            # Keep main_head_dim (e.g. 128 for FA3) when target_dim >= main_head_dim
            enc_hd = main_head_dim if target_dim >= main_head_dim else min(64, target_dim)
            self.enc_n_embd = max(enc_hd, (target_dim // enc_hd) * enc_hd)

        if self.enc_n_head is None or self.enc_n_head <= 0:
            enc_hd = main_head_dim if self.enc_n_embd >= main_head_dim and self.enc_n_embd % main_head_dim == 0 else (
                64 if self.enc_n_embd >= 64 and self.enc_n_embd % 64 == 0 else (
                    32 if self.enc_n_embd >= 32 and self.enc_n_embd % 32 == 0 else self.enc_n_embd
                )
            )
            self.enc_n_head = max(1, self.enc_n_embd // enc_hd)

        if self.enc_n_kv_head is None or self.enc_n_kv_head <= 0:
            self.enc_n_kv_head = self.enc_n_head

        assert self.enc_n_embd % self.enc_n_head == 0, (
            f"enc_n_embd ({self.enc_n_embd}) must be divisible by enc_n_head ({self.enc_n_head})"
        )
        assert self.enc_n_kv_head <= self.enc_n_head and self.enc_n_head % self.enc_n_kv_head == 0

        if self.latent_dim is None or self.latent_dim <= 0:
            self.latent_dim = self.enc_n_embd

        align = 64 if self.latent_dim >= 256 else 32
        if self.idm_hidden is None or self.idm_hidden <= 0:
            self.idm_hidden = min(512, max(128, ((self.latent_dim // 2) // align) * align))

        assert self.sigreg_num_knots >= 3 and self.sigreg_num_knots % 2 == 1, (
            f"sigreg_num_knots must be an odd integer >= 3 (got {self.sigreg_num_knots})"
        )
        assert 0.0 <= self.sigreg_weight < 1.0, (
            f"sigreg_weight must be in [0, 1) for LeJEPA (1 - lambda)*MSE + lambda*SIGReg (got {self.sigreg_weight})"
        )
        assert self.ce_weight >= 0.0, f"ce_weight must be >= 0 (got {self.ce_weight})"
        assert 0.0 <= self.action_dropout <= 1.0, f"action_dropout must be in [0, 1] (got {self.action_dropout})"
        assert self.rollout_weight >= 0.0, f"rollout_weight must be >= 0 (got {self.rollout_weight})"
        assert 0.0 < self.rollout_batch_frac <= 1.0, f"rollout_batch_frac must be in (0, 1] (got {self.rollout_batch_frac})"


@dataclass
class RolloutCache:
    """Functional differentiable cache for autoregressive latent-space rollouts."""
    kv: list[tuple[torch.Tensor, torch.Tensor]]
    prev_x: torch.Tensor


# -----------------------------------------------------------------------------
# Shared helpers for Nanochat sliding window & RoPE

def _compute_window_sizes(window_pattern: str, sequence_len: int, n_layer: int) -> list[tuple[int, int]]:
    pattern = window_pattern.upper()
    assert all(c in "SL" for c in pattern), f"Invalid window_pattern: {pattern}. Use only S and L."
    long_window = sequence_len
    short_window = max(64, -(-long_window // 4 // 128) * 128)
    char_to_window = {"L": (long_window, 0), "S": (short_window, 0)}
    window_sizes = [char_to_window[pattern[i % len(pattern)]] for i in range(n_layer)]
    window_sizes[-1] = (long_window, 0)
    return window_sizes


def _precompute_rotary_embeddings(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    base: float = 100000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
    inv_freq = 1.0 / (base ** (channel_range / head_dim))
    t = torch.arange(seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)
    cos = freqs.cos().to(COMPUTE_DTYPE)[None, :, None, :]
    sin = freqs.sin().to(COMPUTE_DTYPE)[None, :, None, :]
    return cos, sin


# -----------------------------------------------------------------------------
# LeJEPA SIGReg: Epps-Pulley Univariate Test + SlicingUnivariateTest
# Matches official galilai-group/lejepa (Balestriero & LeCun, arXiv:2511.08544)

class EppsPulley(nn.Module):
    """
    Fast Epps-Pulley univariate normality test statistic from LeJEPA.

    Computes:
        T = N_eff * integral_{-t_max}^{t_max} |phi_emp(t) - phi_0(t)|^2 * phi_0(t) dt
    using symmetric trapezoidal quadrature over [0, t_max] (doubled for [-t_max, t_max]),
    where phi_0(t) = exp(-t^2 / 2) is the characteristic function of N(0, 1).
    """
    def __init__(self, t_max: float = 3.0, n_points: int = 17):
        super().__init__()
        assert n_points >= 3 and n_points % 2 == 1, f"n_points must be odd >= 3, got {n_points}"
        self.t_max = float(t_max)
        self.n_points = int(n_points)

        t, phi, weights = self._build_quadrature(self.t_max, self.n_points, device=torch.device("cpu"))
        self.register_buffer("t", t, persistent=False)
        self.register_buffer("phi", phi, persistent=False)
        self.register_buffer("weights", weights, persistent=False)

    @staticmethod
    def _build_quadrature(t_max: float, n_points: int, device: torch.device):
        t = torch.linspace(0.0, t_max, n_points, dtype=torch.float32, device=device)
        dt = t_max / (n_points - 1)
        weights = torch.full((n_points,), 2.0 * dt, dtype=torch.float32, device=device)
        weights[0] = dt
        weights[-1] = dt
        phi = torch.exp(-0.5 * t.square())
        weights = weights * phi
        return t, phi, weights

    def reset_buffers(self, device: torch.device):
        t, phi, weights = self._build_quadrature(self.t_max, self.n_points, device=device)
        self.t = t
        self.phi = phi
        self.weights = weights

    def forward(self, x_proj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_proj: Float32 tensor of shape (*, N, K) where N is sample count and K is slices.
        Returns:
            Float32 tensor of shape (*, K) with Epps-Pulley statistics.
        """
        N = x_proj.size(-2)
        x_t = x_proj.unsqueeze(-1) * self.t  # (*, N, K, n_points)
        cos_mean = torch.cos(x_t).mean(dim=-3)  # (*, K, n_points)
        sin_mean = torch.sin(x_t).mean(dim=-3)  # (*, K, n_points)

        use_ddp = is_ddp_initialized()
        world_size = dist.get_world_size() if use_ddp else 1
        if use_ddp:
            import torch.distributed.nn.functional as dist_fn
            cos_mean = dist_fn.all_reduce(cos_mean, op=dist.ReduceOp.SUM) / world_size
            sin_mean = dist_fn.all_reduce(sin_mean, op=dist.ReduceOp.SUM) / world_size

        err = (cos_mean - self.phi).square() + sin_mean.square()
        return (err @ self.weights) * float(N * world_size)


class SIGReg(nn.Module):
    """
    Sketched Isotropic Gaussian Regularizer (LeJEPA, arXiv:2511.08544).

    Implements SlicingUnivariateTest(EppsPulley(t_max=3.0, n_points=17), num_slices=1024):
    - Draws M random unit directions A on the hypersphere S^(D-1) synchronized across DDP ranks.
    - Projects encoder latents onto A in memory-bounded chunks (mathematically identical to full matmul).
    - Evaluates Epps-Pulley normality test on each 1D slice and averages across slices and groups.
    - For 3D sequence batches (B, T, D), groups along (T, B, D) so the global effective group size
      N_eff = local_g * world_size stays in LeJEPA's B=256 sweet spot regardless of B, T, or GPUs.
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
        self.num_slices = int(num_slices)
        self.num_knots = int(num_knots)
        self.t_max = float(t_max)
        self.group_size = int(group_size)
        self.slice_chunk = int(slice_chunk)
        self.univariate_test = EppsPulley(t_max=self.t_max, n_points=self.num_knots)

    def reset_buffers(self, device: torch.device):
        self.univariate_test.reset_buffers(device=device)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z: Encoder latent representations of shape (B, T, D) or (*, N, D).
        Returns:
            Scalar fp32 SIGReg test statistic (unweighted by lambda).
        """
        D = z.size(-1)
        device = z.device
        use_ddp = is_ddp_initialized()
        world_size = dist.get_world_size() if use_ddp else 1

        if z.ndim == 3:
            B, T, _ = z.shape
            total_n = B * T
            # Target global N_eff = local_g * world_size ≈ group_size (LeJEPA B=256 regime)
            target_local_g = max(1, self.group_size // world_size)
            local_g = min(total_n, max(B, target_local_g))
            num_g = max(1, total_n // local_g)
            use_n = num_g * local_g
            # Transpose to (T, B, D) first so each group spans across all B sequences cleanly
            x = z.transpose(0, 1).reshape(total_n, D)[:use_n].reshape(num_g, local_g, D).float()
        elif z.ndim == 2:
            x = z.unsqueeze(0).float()  # (1, N, D)
        else:
            N = z.size(-2)
            x = z.reshape(-1, N, D).float()

        num_groups = x.size(0)

        # Sample random unit directions A on S^(D-1), identical across all DDP ranks
        with torch.no_grad():
            A = torch.randn((D, self.num_slices), device=device, dtype=torch.float32)
            if use_ddp:
                dist.broadcast(A, src=0)
            A = A / A.norm(p=2, dim=0, keepdim=True).clamp_min(1e-8)

        total_stat = torch.zeros((), device=device, dtype=torch.float32)
        chunk = max(1, self.slice_chunk)
        for start in range(0, self.num_slices, chunk):
            end = min(start + chunk, self.num_slices)
            proj = x @ A[:, start:end]  # (num_groups, N, M_c)
            stats = self.univariate_test(proj)  # (num_groups, M_c)
            total_stat = total_stat + stats.sum()

        return total_stat / float(num_groups * self.num_slices)


# -----------------------------------------------------------------------------
# Action Encoder (Inverse Dynamics Model)

class ActionEncoder(nn.Module):
    """
    Takes two consecutive continuous encoder latents (z_t, z_{t+1}) and outputs a
    Gaussian latent action posterior q(a_t | z_t, z_{t+1}) = N(mu, std^2) with KL
    divergence against the standard normal prior N(0, I).

    Inputs are detached inside the action encoder so the KL term regularizes the
    action bottleneck rather than collapsing the encoder representations.
    """
    def __init__(self, config: WorldModelConfig):
        super().__init__()
        self.latent_dim = config.latent_dim
        self.action_dim = config.action_dim
        self.free_bits = config.kl_free_bits
        self.fixed_std = float(config.action_fixed_std)
        hidden = config.idm_hidden

        self.fc1 = Linear(2 * config.latent_dim, hidden, bias=False)
        self.fc2 = Linear(hidden, hidden, bias=False)
        self.mu_head = Linear(hidden, config.action_dim, bias=False)
        if self.fixed_std <= 0.0:
            self.logstd_head = Linear(hidden, config.action_dim, bias=False)
        else:
            self.logstd_head = None

    def _encode_params(self, z_curr: torch.Tensor, z_next: torch.Tensor) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        pair = torch.cat([z_curr.detach(), z_next.detach()], dim=-1)
        h = F.silu(norm(self.fc1(pair)))
        h = F.silu(norm(self.fc2(h)))
        mu = self.mu_head(h)
        if self.logstd_head is not None:
            logstd = self.logstd_head(h).clamp(-6.0, 2.0)
        else:
            logstd = None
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
        mu32 = mu.float()
        if logstd is not None:
            logstd32 = logstd.float()
            std32 = torch.exp(logstd32)
            # KL(N(mu, std^2) || N(0, I)) per dimension
            kl_per_dim = 0.5 * (mu32.square() + std32.square() - 1.0 - 2.0 * logstd32)
        else:
            std32 = torch.full_like(mu32, self.fixed_std)
            # Exact L2 Gaussian KL wrt fixed isotropic smoothing std (prevents variance smuggling)
            kl_per_dim = 0.5 * mu32.square()

        if sample:
            action32 = mu32 + std32 * torch.randn_like(mu32)
        else:
            action32 = mu32
        action = action32.to(mu.dtype)

        if self.free_bits > 0.0:
            kl_loss = kl_per_dim.clamp(min=self.free_bits).sum(dim=-1).mean()
        else:
            kl_loss = kl_per_dim.sum(dim=-1).mean()
        kl_raw = kl_per_dim.sum(dim=-1).mean()
        return action, kl_loss, kl_raw, mu32, std32


# -----------------------------------------------------------------------------
# Shared Nanochat Transformer Building Blocks

class WorldCausalSelfAttention(nn.Module):
    """
    Nanochat original Causal Self-Attention (RoPE, QK-norm * 1.2, GQA, FA3/SDPA)
    supporting both training and differentiable functional KV-cache rollouts.
    """
    def __init__(self, n_embd: int, n_head: int, n_kv_head: int, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.n_embd = n_embd
        self.head_dim = n_embd // n_head
        assert n_embd % n_head == 0
        assert n_kv_head <= n_head and n_head % n_kv_head == 0

        self.c_q = Linear(n_embd, n_head * self.head_dim, bias=False)
        self.c_k = Linear(n_embd, n_kv_head * self.head_dim, bias=False)
        self.c_v = Linear(n_embd, n_kv_head * self.head_dim, bias=False)
        self.c_proj = Linear(n_embd, n_embd, bias=False)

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
    """Nanochat original ReLU^2 MLP."""
    def __init__(self, n_embd: int):
        super().__init__()
        self.c_fc = Linear(n_embd, 4 * n_embd, bias=False)
        self.c_proj = Linear(4 * n_embd, n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.relu(self.c_fc(x)).square())


class StandardBlock(nn.Module):
    """Standard Nanochat causal Transformer block (used by Encoder & Decoder)."""
    def __init__(self, n_embd: int, n_head: int, n_kv_head: int, layer_idx: int):
        super().__init__()
        self.attn = WorldCausalSelfAttention(n_embd, n_head, n_kv_head, layer_idx)
        self.mlp = WorldMLP(n_embd)

    def forward(
        self,
        x: torch.Tensor,
        cos_sin: tuple[torch.Tensor, torch.Tensor],
        window_size: tuple[int, int],
    ) -> torch.Tensor:
        attn_out, _ = self.attn(norm(x), cos_sin, window_size)
        x = x + attn_out
        x = x + self.mlp(norm(x))
        return x


class AdaLN(nn.Module):
    """
    Adaptive Layer/RMSNorm modulation conditioned on the latent action a_t.
    Produces (shift_attn, scale_attn, gate_attn, shift_mlp, scale_mlp, gate_mlp).
    """
    def __init__(self, action_dim: int, n_embd: int):
        super().__init__()
        self.proj = Linear(action_dim, 6 * n_embd, bias=False)

    def forward(self, action: torch.Tensor):
        return self.proj(action).chunk(6, dim=-1)


class WorldBlock(nn.Module):
    """Nanochat Transformer block conditioned on latent action via AdaLN."""
    def __init__(self, n_embd: int, n_head: int, n_kv_head: int, action_dim: int, layer_idx: int):
        super().__init__()
        self.attn = WorldCausalSelfAttention(n_embd, n_head, n_kv_head, layer_idx)
        self.mlp = WorldMLP(n_embd)
        self.ada = AdaLN(action_dim, n_embd)

    def forward(self, x, action, cos_sin, window_size, past_kv=None, use_cache=False):
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.ada(action)
        h_a = norm(x) * (1.0 + scale_a) + shift_a
        attn_out, new_kv = self.attn(h_a, cos_sin, window_size, past_kv=past_kv, use_cache=use_cache)
        x = x + (1.0 + gate_a) * attn_out
        h_m = norm(x) * (1.0 + scale_m) + shift_m
        x = x + (1.0 + gate_m) * self.mlp(h_m)
        return x, new_kv


# -----------------------------------------------------------------------------
# 1. Causal Text Encoder (tokens -> continuous contextual latents)

class CausalTextEncoder(nn.Module):
    """
    Causal self-attention Transformer encoder (~1/8 size of the main Transformer).
    Maps discrete BPE token sequences (B, T) into continuous contextual latent
    representations z (B, T, latent_dim) regularized by SIGReg.
    """
    def __init__(self, config: WorldModelConfig, padded_vocab_size: int):
        super().__init__()
        self.config = config
        self.n_layer = config.enc_n_layer
        self.n_embd = config.enc_n_embd
        self.n_head = config.enc_n_head
        self.n_kv_head = config.enc_n_kv_head
        self.latent_dim = config.latent_dim
        self.smear_channels = min(24, self.n_embd)
        self.window_sizes = _compute_window_sizes(config.window_pattern, config.sequence_len, self.n_layer)

        self.wte = nn.Embedding(padded_vocab_size, self.n_embd)
        self.h = nn.ModuleList([
            StandardBlock(self.n_embd, self.n_head, self.n_kv_head, i)
            for i in range(self.n_layer)
        ])
        # Unconstrained linear projection after final norm so z can match SIGReg's N(0, I)
        self.out_proj = Linear(self.n_embd, self.latent_dim, bias=False)

        self.resid_lambdas = nn.Parameter(torch.ones(self.n_layer))
        self.x0_lambdas = nn.Parameter(torch.zeros(self.n_layer))
        self.smear_gate = Linear(self.smear_channels, 1, bias=False)
        self.smear_lambda = nn.Parameter(torch.zeros(1))
        self.backout_lambda = nn.Parameter(0.2 * torch.ones(1))

        self.rotary_seq_len = config.sequence_len * 4
        head_dim = self.n_embd // self.n_head
        cos, sin = _precompute_rotary_embeddings(self.rotary_seq_len, head_dim, device=self.wte.weight.device)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        B, T = token_ids.shape
        assert T <= self.cos.size(1), f"Sequence length {T} exceeds encoder rotary cache {self.cos.size(1)}"
        cos_sin = (self.cos[:, :T], self.sin[:, :T])

        x = norm(self.wte(token_ids).to(COMPUTE_DTYPE))
        if T > 1:
            gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :self.smear_channels]))
            x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)

        x0 = x
        backout_layer = self.n_layer // 2
        x_backout = None
        for i, block in enumerate(self.h):
            x = self.resid_lambdas[i].to(x.dtype) * x + self.x0_lambdas[i].to(x.dtype) * x0
            x = block(x, cos_sin, self.window_sizes[i])
            if i == backout_layer:
                x_backout = x

        if x_backout is not None:
            x = x - self.backout_lambda.to(x.dtype) * x_backout
        x = norm(x)
        return self.out_proj(x)


# -----------------------------------------------------------------------------
# 2. Main Transformer Body (Causal Latent World Model with AdaLN Action Conditioning)

class CausalLatentTransformer(nn.Module):
    """
    Main Nanochat GPT-style causal Transformer conditioned on latent actions a_t
    via Adaptive Layer Norm (AdaLN).

    Takes current continuous latent sequence z_in (B, T, latent_dim) and actions
    a_in (B, T, action_dim) and predicts next continuous latents z_hat (B, T, latent_dim).
    """
    def __init__(self, config: WorldModelConfig):
        super().__init__()
        self.config = config
        self.n_layer = config.n_layer
        self.n_embd = config.n_embd
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.latent_dim = config.latent_dim
        self.smear_channels = min(24, self.n_embd)
        self.window_sizes = _compute_window_sizes(config.window_pattern, config.sequence_len, self.n_layer)

        self.in_proj = Linear(self.latent_dim, self.n_embd, bias=False)
        self.h = nn.ModuleList([
            WorldBlock(self.n_embd, self.n_head, self.n_kv_head, config.action_dim, i)
            for i in range(self.n_layer)
        ])
        self.final_ada = Linear(config.action_dim, 2 * self.n_embd, bias=False)
        self.pred_head = Linear(self.n_embd, self.latent_dim, bias=False)

        # Nanochat original per-layer scalars, smear, and mid-layer backout
        self.resid_lambdas = nn.Parameter(torch.ones(self.n_layer))
        self.x0_lambdas = nn.Parameter(torch.zeros(self.n_layer))
        self.smear_gate = Linear(self.smear_channels, 1, bias=False)
        self.smear_lambda = nn.Parameter(torch.zeros(1))
        self.backout_lambda = nn.Parameter(0.2 * torch.ones(1))

        self.rotary_seq_len = config.sequence_len * 4
        head_dim = self.n_embd // self.n_head
        cos, sin = _precompute_rotary_embeddings(self.rotary_seq_len, head_dim, device=self.pred_head.weight.device)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(
        self,
        z_in: torch.Tensor,
        a_in: torch.Tensor,
        cache: Optional[RolloutCache] = None,
        use_cache: bool = False,
    ):
        B, T, _ = z_in.shape
        past_kv = None if cache is None else cache.kv
        T0 = 0 if past_kv is None else past_kv[0][0].size(1)
        assert T0 + T <= self.cos.size(1), f"Sequence length {T0 + T} exceeds rotary cache {self.cos.size(1)}"
        cos_sin = (self.cos[:, T0:T0 + T], self.sin[:, T0:T0 + T])

        a = a_in.to(COMPUTE_DTYPE)
        x = norm(self.in_proj(z_in.to(COMPUTE_DTYPE)))
        x_last_pre_smear = x[:, -1:, :]

        # Nanochat smear: mix previous normalized hidden state into current position
        if cache is None:
            if T > 1:
                gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :self.smear_channels]))
                x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
        else:
            prev_x = cache.prev_x
            if T == 1:
                gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, :, :self.smear_channels]))
                x = x + gate * prev_x
            else:
                x_prev_all = torch.cat([prev_x, x[:, :-1]], dim=1)
                gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, :, :self.smear_channels]))
                x = x + gate * x_prev_all

        x0 = x
        backout_layer = self.n_layer // 2
        x_backout = None
        new_kv = [] if use_cache else None

        for i, block in enumerate(self.h):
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
            return z_pred, RolloutCache(kv=new_kv, prev_x=x_last_pre_smear)
        return z_pred


# -----------------------------------------------------------------------------
# 3. Causal Text Decoder (continuous latents -> discrete token logits)

class CausalTextDecoder(nn.Module):
    """
    Causal self-attention Transformer decoder (same size as CausalTextEncoder)
    sitting on top of the main Transformer predictor.

    Takes continuous latent representations (B, T, latent_dim) and decodes them
    back into discrete BPE token logits (B, T, vocab_size).
    """
    def __init__(self, config: WorldModelConfig, padded_vocab_size: int):
        super().__init__()
        self.config = config
        self.n_layer = config.enc_n_layer
        self.n_embd = config.enc_n_embd
        self.n_head = config.enc_n_head
        self.n_kv_head = config.enc_n_kv_head
        self.latent_dim = config.latent_dim
        self.smear_channels = min(24, self.n_embd)
        self.window_sizes = _compute_window_sizes(config.window_pattern, config.sequence_len, self.n_layer)

        self.in_proj = Linear(self.latent_dim, self.n_embd, bias=False)
        self.h = nn.ModuleList([
            StandardBlock(self.n_embd, self.n_head, self.n_kv_head, i)
            for i in range(self.n_layer)
        ])
        self.lm_head = Linear(self.n_embd, padded_vocab_size, bias=False)

        self.resid_lambdas = nn.Parameter(torch.ones(self.n_layer))
        self.x0_lambdas = nn.Parameter(torch.zeros(self.n_layer))
        self.smear_gate = Linear(self.smear_channels, 1, bias=False)
        self.smear_lambda = nn.Parameter(torch.zeros(1))
        self.backout_lambda = nn.Parameter(0.2 * torch.ones(1))

        self.rotary_seq_len = config.sequence_len * 4
        head_dim = self.n_embd // self.n_head
        cos, sin = _precompute_rotary_embeddings(self.rotary_seq_len, head_dim, device=self.lm_head.weight.device)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, z_seq: torch.Tensor) -> torch.Tensor:
        B, T, _ = z_seq.shape
        assert T <= self.cos.size(1), f"Sequence length {T} exceeds decoder rotary cache {self.cos.size(1)}"
        cos_sin = (self.cos[:, :T], self.sin[:, :T])

        x = norm(self.in_proj(z_seq.to(COMPUTE_DTYPE)))
        if T > 1:
            gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :self.smear_channels]))
            x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)

        x0 = x
        backout_layer = self.n_layer // 2
        x_backout = None
        for i, block in enumerate(self.h):
            x = self.resid_lambdas[i].to(x.dtype) * x + self.x0_lambdas[i].to(x.dtype) * x0
            x = block(x, cos_sin, self.window_sizes[i])
            if i == backout_layer:
                x_backout = x

        if x_backout is not None:
            x = x - self.backout_lambda.to(x.dtype) * x_backout
        x = norm(x)
        logits = self.lm_head(x)[..., :self.config.vocab_size].float()
        if self.config.logit_softcap > 0.0:
            cap = self.config.logit_softcap
            logits = cap * torch.tanh(logits / cap)
        return logits


# -----------------------------------------------------------------------------
# Full Continuous Latent-Space Language World Model

class LatentWorldModel(nn.Module):
    """
    Continuous Latent-Space Language World Model (LLWM):

      token_ids (B, T+1) -> CausalTextEncoder -> z (B, T+1, D_z)  [SIGReg on z]
      z_curr = z[:, :-1], z_next = z[:, 1:]
      a_t ~ ActionEncoder(sg(z_curr), sg(z_next))                 [KL on a_t]
      z_hat_{t+1} = CausalLatentTransformer(z_curr, a_t)          [MSE(z_hat, z_next)]
      logits = CausalTextDecoder(z_hat_{t+1})                     [CE(logits, y) end-to-end]
    """
    def __init__(self, config: WorldModelConfig, pad_vocab_size_to: int = 64):
        super().__init__()
        self.config = config
        padded_vocab = ((config.vocab_size + pad_vocab_size_to - 1) // pad_vocab_size_to) * pad_vocab_size_to
        if padded_vocab != config.vocab_size:
            print0(f"Padding vocab_size from {config.vocab_size} to {padded_vocab} for efficiency")
        self.padded_vocab_size = padded_vocab

        self.encoder = CausalTextEncoder(config, padded_vocab)
        self.action_encoder = ActionEncoder(config)
        self.predictor = CausalLatentTransformer(config)
        self.decoder = CausalTextDecoder(config, padded_vocab)
        self.sigreg = SIGReg(
            num_slices=config.sigreg_num_slices,
            num_knots=config.sigreg_num_knots,
            t_max=config.sigreg_t_max,
            group_size=config.sigreg_group_size,
            slice_chunk=config.sigreg_slice_chunk,
        )

    @staticmethod
    def _init_standard_transformer(module: nn.Module, n_embd: int, n_layer: int):
        s = (3.0 ** 0.5) * (n_embd ** -0.5)
        for block in module.h:
            nn.init.uniform_(block.attn.c_q.weight, -s, s)
            nn.init.uniform_(block.attn.c_k.weight, -s, s)
            nn.init.uniform_(block.attn.c_v.weight, -s, s)
            nn.init.zeros_(block.attn.c_proj.weight)
            nn.init.uniform_(block.mlp.c_fc.weight, -s * 0.4, s * 0.4)
            nn.init.zeros_(block.mlp.c_proj.weight)
        for i in range(n_layer):
            module.resid_lambdas.data[i] = 1.15 - (0.10 * i / max(n_layer - 1, 1))
            module.x0_lambdas.data[i] = 0.20 - (0.15 * i / max(n_layer - 1, 1))
        nn.init.zeros_(module.smear_lambda)
        nn.init.constant_(module.backout_lambda, 0.2)
        nn.init.uniform_(module.smear_gate.weight, 0.0, 0.02)

    @torch.no_grad()
    def init_weights(self):
        """Initialize all weights and non-persistent buffers (safe after meta-device to_empty)."""
        cfg = self.config
        device = self.encoder.wte.weight.device

        # 1. Causal Text Encoder
        nn.init.normal_(self.encoder.wte.weight, mean=0.0, std=0.8)
        self._init_standard_transformer(self.encoder, cfg.enc_n_embd, cfg.enc_n_layer)
        # Unit-variance projection after RMSNorm -> z starts near N(0, I) to match SIGReg
        nn.init.normal_(self.encoder.out_proj.weight, mean=0.0, std=cfg.enc_n_embd ** -0.5)
        enc_hd = cfg.enc_n_embd // cfg.enc_n_head
        enc_cos, enc_sin = _precompute_rotary_embeddings(self.encoder.rotary_seq_len, enc_hd, device=device)
        self.encoder.cos = enc_cos
        self.encoder.sin = enc_sin

        # 2. Action Encoder (IDM)
        s_idm = (3.0 ** 0.5) * (cfg.idm_hidden ** -0.5)
        nn.init.uniform_(self.action_encoder.fc1.weight, -s_idm, s_idm)
        nn.init.uniform_(self.action_encoder.fc2.weight, -s_idm, s_idm)
        nn.init.normal_(self.action_encoder.mu_head.weight, mean=0.0, std=0.02)
        if self.action_encoder.logstd_head is not None:
            nn.init.normal_(self.action_encoder.logstd_head.weight, mean=0.0, std=0.02)

        # 3. Main Transformer Predictor Body (Nanochat init + near-zero AdaLN init)
        s_in = (3.0 ** 0.5) * (cfg.latent_dim ** -0.5)
        nn.init.uniform_(self.predictor.in_proj.weight, -s_in, s_in)
        nn.init.normal_(self.predictor.pred_head.weight, mean=0.0, std=cfg.n_embd ** -0.5)
        self._init_standard_transformer(self.predictor, cfg.n_embd, cfg.n_layer)
        for block in self.predictor.h:
            nn.init.normal_(block.ada.proj.weight, mean=0.0, std=1e-3)
        nn.init.normal_(self.predictor.final_ada.weight, mean=0.0, std=1e-3)
        main_hd = cfg.n_embd // cfg.n_head
        pred_cos, pred_sin = _precompute_rotary_embeddings(self.predictor.rotary_seq_len, main_hd, device=device)
        self.predictor.cos = pred_cos
        self.predictor.sin = pred_sin

        # 4. Causal Text Decoder (same size as Encoder)
        nn.init.uniform_(self.decoder.in_proj.weight, -s_in, s_in)
        self._init_standard_transformer(self.decoder, cfg.enc_n_embd, cfg.enc_n_layer)
        nn.init.normal_(self.decoder.lm_head.weight, mean=0.0, std=0.001)
        dec_cos, dec_sin = _precompute_rotary_embeddings(self.decoder.rotary_seq_len, enc_hd, device=device)
        self.decoder.cos = dec_cos
        self.decoder.sin = dec_sin

        # 5. SIGReg quadrature buffers
        self.sigreg.reset_buffers(device=device)

        # Cast embeddings to COMPUTE_DTYPE (except fp16 where GradScaler expects fp32)
        if COMPUTE_DTYPE != torch.float16:
            self.encoder.wte.to(dtype=COMPUTE_DTYPE)

    def get_device(self) -> torch.device:
        return self.encoder.wte.weight.device

    @staticmethod
    def _scalar_count(mod: nn.Module) -> int:
        return (
            mod.resid_lambdas.numel()
            + mod.x0_lambdas.numel()
            + mod.smear_gate.weight.numel()
            + mod.smear_lambda.numel()
            + mod.backout_lambda.numel()
        )

    def num_scaling_params(self) -> dict[str, int]:
        enc_wte = sum(p.numel() for p in self.encoder.wte.parameters())
        enc_matrices = sum(p.numel() for block in self.encoder.h for p in block.parameters())
        enc_proj = sum(p.numel() for p in self.encoder.out_proj.parameters())
        enc_scalars = self._scalar_count(self.encoder)
        enc_total = enc_wte + enc_matrices + enc_proj + enc_scalars

        action_params = sum(p.numel() for p in self.action_encoder.parameters())

        pred_in = sum(p.numel() for p in self.predictor.in_proj.parameters())
        pred_matrices = sum(
            p.numel()
            for block in self.predictor.h
            for p in (*block.attn.parameters(), *block.mlp.parameters())
        )
        pred_ada = (
            sum(p.numel() for block in self.predictor.h for p in block.ada.parameters())
            + sum(p.numel() for p in self.predictor.final_ada.parameters())
        )
        pred_head = sum(p.numel() for p in self.predictor.pred_head.parameters())
        pred_scalars = self._scalar_count(self.predictor)
        pred_total = pred_in + pred_matrices + pred_ada + pred_head + pred_scalars

        dec_in = sum(p.numel() for p in self.decoder.in_proj.parameters())
        dec_matrices = sum(p.numel() for block in self.decoder.h for p in block.parameters())
        dec_lm_head = sum(p.numel() for p in self.decoder.lm_head.parameters())
        dec_scalars = self._scalar_count(self.decoder)
        dec_total = dec_in + dec_matrices + dec_lm_head + dec_scalars

        total = enc_total + action_params + pred_total + dec_total
        assert total == sum(p.numel() for p in self.parameters()), "Parameter count mismatch"
        return {
            "encoder_wte": enc_wte,
            "encoder_matrices": enc_matrices,
            "encoder_proj": enc_proj,
            "encoder_total": enc_total,
            "action_encoder": action_params,
            "predictor_matrices": pred_matrices,
            "predictor_ada": pred_ada,
            "predictor_proj": pred_in + pred_head,
            "predictor_total": pred_total,
            "decoder_matrices": dec_matrices,
            "decoder_lm_head": dec_lm_head,
            "decoder_proj": dec_in,
            "decoder_total": dec_total,
            "scalars": enc_scalars + pred_scalars + dec_scalars,
            "total": total,
        }

    def estimate_flops(self) -> float:
        """Estimated training FLOPs (fwd+bwd) per token across Encoder, Predictor, Decoder, and ActionEncoder."""
        t = self.config.sequence_len
        attn_flops = 0
        for mod in (self.encoder, self.predictor, self.decoder):
            h = mod.n_head
            q = mod.n_embd // mod.n_head
            for window, _ in mod.window_sizes:
                eff_seq = t if window < 0 else min(window, t)
                attn_flops += 12 * h * q * eff_seq
        # Use nn.Linear so both Linear and Float8Linear are counted accurately for MFU
        matmul_params = sum(m.weight.numel() for m in self.modules() if isinstance(m, nn.Linear))
        return float(6 * matmul_params + attn_flops)

    def setup_optimizer(
        self,
        matrix_lr: float = 0.02,
        embedding_lr: float = 0.2,
        unembedding_lr: float = 0.004,
        action_lr: float = 0.002,
        head_lr: float = 0.004,
        scalar_lr: float = 0.5,
        weight_decay: float = 0.05,
    ) -> MuonAdamW:
        """
        Configure Nanochat's MuonAdamW optimizer:
        - All 2D Transformer block matrices (attn + mlp across Encoder, Predictor, Decoder) -> Muon (stacked by shape)
        - Token embeddings `encoder.wte`, `decoder.lm_head`, projections, ActionEncoder, AdaLN, scalars -> AdamW
        """
        main_lr_scale = (self.config.n_embd / 768) ** -0.5
        enc_lr_scale = (self.config.enc_n_embd / 768) ** -0.5
        print0(
            f"Scaling AdamW LRs by (d_main/768)^-0.5 = {main_lr_scale:.6f}, "
            f"(d_enc/768)^-0.5 = {enc_lr_scale:.6f}"
        )

        # Muon 2D Transformer block matrices (Encoder + Predictor + Decoder)
        matrix_params = (
            [p for block in self.encoder.h for p in block.parameters()]
            + [
                p
                for block in self.predictor.h
                for p in (*block.attn.parameters(), *block.mlp.parameters())
            ]
            + [p for block in self.decoder.h for p in block.parameters()]
        )

        # AdamW parameter groups
        wte_params = list(self.encoder.wte.parameters())
        enc_out_params = list(self.encoder.out_proj.parameters())
        lm_head_params = list(self.decoder.lm_head.parameters())
        dec_in_params = list(self.decoder.in_proj.parameters())
        action_params = list(self.action_encoder.parameters())
        ada_params = [
            p for block in self.predictor.h for p in block.ada.parameters()
        ] + list(self.predictor.final_ada.parameters())
        pred_proj_params = list(self.predictor.in_proj.parameters()) + list(self.predictor.pred_head.parameters())

        resid_params = [self.encoder.resid_lambdas, self.predictor.resid_lambdas, self.decoder.resid_lambdas]
        x0_params = [self.encoder.x0_lambdas, self.predictor.x0_lambdas, self.decoder.x0_lambdas]
        smear_params = [
            self.encoder.smear_gate.weight, self.encoder.smear_lambda, self.encoder.backout_lambda,
            self.predictor.smear_gate.weight, self.predictor.smear_lambda, self.predictor.backout_lambda,
            self.decoder.smear_gate.weight, self.decoder.smear_lambda, self.decoder.backout_lambda,
        ]

        total_grouped = (
            len(matrix_params) + len(wte_params) + len(enc_out_params) + len(lm_head_params)
            + len(dec_in_params) + len(action_params) + len(ada_params) + len(pred_proj_params)
            + len(resid_params) + len(x0_params) + len(smear_params)
        )
        assert total_grouped == len(list(self.parameters())), "Optimizer parameter grouping mismatch"

        param_groups = [
            dict(kind="adamw", params=wte_params, lr=embedding_lr * enc_lr_scale, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.001),
            # encoder.out_proj is regulated to N(0, I) by SIGReg (weight_decay=0 avoids fighting SIGReg's variance)
            dict(kind="adamw", params=enc_out_params, lr=head_lr * enc_lr_scale, betas=(0.8, 0.96), eps=1e-10, weight_decay=0.0),
            dict(kind="adamw", params=lm_head_params, lr=unembedding_lr * enc_lr_scale, betas=(0.8, 0.96), eps=1e-10, weight_decay=0.01),
            dict(kind="adamw", params=dec_in_params, lr=head_lr * enc_lr_scale, betas=(0.8, 0.96), eps=1e-10, weight_decay=0.01),
            dict(kind="adamw", params=action_params, lr=action_lr * enc_lr_scale, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.01),
            dict(kind="adamw", params=ada_params, lr=head_lr * main_lr_scale, betas=(0.8, 0.96), eps=1e-10, weight_decay=0.01),
            dict(kind="adamw", params=pred_proj_params, lr=head_lr * main_lr_scale, betas=(0.8, 0.96), eps=1e-10, weight_decay=0.01),
            dict(kind="adamw", params=resid_params, lr=scalar_lr * 0.01, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.05),
            dict(kind="adamw", params=x0_params, lr=scalar_lr, betas=(0.96, 0.95), eps=1e-10, weight_decay=0.0),
            dict(kind="adamw", params=smear_params, lr=0.2, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0),
        ]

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

        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
            torch._dynamo.config.recompile_limit = max(getattr(torch._dynamo.config, "recompile_limit", 8), 128)
            torch._dynamo.config.cache_size_limit = max(getattr(torch._dynamo.config, "cache_size_limit", 8), 128)

        optimizer = MuonAdamW(param_groups)
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
        return optimizer

    def encode(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Encode discrete token IDs (B, T) -> continuous contextual latents (B, T, latent_dim)."""
        return self.encoder(token_ids)

    def decode(self, z_seq: torch.Tensor) -> torch.Tensor:
        """Decode continuous latents (B, T, latent_dim) -> token logits (B, T, vocab_size)."""
        return self.decoder(z_seq)

    @torch.no_grad()
    def decode_ids(self, z_seq: torch.Tensor) -> torch.Tensor:
        """Greedy-decode continuous latents (B, T, latent_dim) -> token IDs (B, T)."""
        return self.decoder(z_seq).argmax(dim=-1)

    def forward(
        self,
        token_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        kl_weight: Optional[float] = None,
        sample_action: bool = True,
        compute_decode_metrics: bool = False,
        return_outputs: bool = False,
    ):
        """
        Full end-to-end training/evaluation forward pass:
          1. Encode full token sequence with CausalTextEncoder -> continuous latents z
          2. Apply LeJEPA SIGReg directly to encoder representations z
          3. Infer latent actions a_t from consecutive detached latents (sg(z_t), sg(z_{t+1}))
          4. Predict next continuous latent z_hat_{t+1} = CausalLatentTransformer(z_t, a_t) via MSE
          5. Decode predicted latents back into token logits with CausalTextDecoder via CE (end-to-end)

        Supports either:
          - Nanochat dataloader convention: `model(x, y)` where x=(B, T), y=(B, T) shifted by +1.
          - Single sequence convention: `model(seq_ids)` where seq_ids=(B, T_full), T_full >= 2.

        NO stop-gradient is applied to MSE targets (SIGReg prevents collapse).
        """
        cfg = self.config
        eff_kl_weight = cfg.kl_weight if kl_weight is None else kl_weight

        if targets is not None:
            full_ids = torch.cat([token_ids, targets[:, -1:]], dim=1)
            target_ids = targets
        else:
            assert token_ids.size(1) >= 2, f"Need at least 2 tokens (got {token_ids.size(1)})"
            full_ids = token_ids
            target_ids = token_ids[:, 1:]

        # 1. Causal Transformer Encoder: text tokens -> continuous contextual latents z (B, T+1, D_z)
        z = self.encoder(full_ids)
        z_curr = z[:, :-1]  # (B, T, D_z)
        z_next = z[:, 1:]   # (B, T, D_z)

        # 2. SIGReg on encoder representations z (LeJEPA isotropic Gaussian regularizer)
        if cfg.sigreg_weight > 0.0:
            sigreg_loss = self.sigreg(z)
        else:
            sigreg_loss = torch.zeros((), device=z.device, dtype=torch.float32)

        # 3. Action Encoder on consecutive detached latents (sg(z_t), sg(z_{t+1}))
        action, kl_loss, kl_raw, action_mu, action_std = self.action_encoder(
            z_curr, z_next, sample=sample_action
        )

        # Apply optional no_action ablation or deterministic-count sequence-level action dropout
        # (last n_drop sequences of the shuffled batch use a=0 -> fluent prior, zero variance noise)
        B = z_curr.size(0)
        if cfg.no_action:
            action_eff = torch.zeros_like(action)
            b_act = B
        elif self.training and cfg.action_dropout > 0.0 and B >= 2:
            n_drop = min(B - 1, max(1, int(round(B * cfg.action_dropout))))
            b_act = B - n_drop
            action_eff = torch.cat([action[:b_act], torch.zeros_like(action[b_act:])], dim=0)
        else:
            action_eff = action
            b_act = B

        # 4. Main Transformer predicts next latent z_hat_{t+1} from (z_t, a_t) via AdaLN
        z_pred = self.predictor(z_curr, action_eff)  # (B, T, D_z)

        # 5. MSE next-latent prediction loss in fp32 ONLY on action-active sequences ([:b_act])
        #    so unpredictable a=0 sequences do not pull Encoder to warp/collapse against SIGReg.
        #    Optional detached MSE anchor on action-dropped sequences ([b_act:]) keeps z_pred(a=0)
        #    aligned to the z_next manifold without sending gradients into Encoder.
        z_target = z_next.detach() if cfg.stop_grad_mse else z_next
        pred_loss = F.mse_loss(z_pred[:b_act].float(), z_target[:b_act].float())
        zero_mse = torch.zeros((), device=z.device, dtype=torch.float32)
        if self.training and cfg.zero_mse_weight > 0.0 and b_act < B:
            zero_mse = F.mse_loss(z_pred[b_act:].float(), z_next[b_act:].detach().float())

        # 6. Causal Text Decoder sits on top of the main Transformer (end-to-end CE on ALL sequences,
        #    training both sharp a!=0 reconstruction and calibrated multimodal a=0 prior)
        logits = self.decoder(z_pred)  # (B, T, vocab_size) fp32
        ce_loss = F.cross_entropy(
            logits.reshape(-1, cfg.vocab_size),
            target_ids.reshape(-1),
        )

        # 7. Optional 2-step scheduled-sampling rollout loss on action-active sub-batch ([:b_roll]).
        #    Inputs and targets are detached so rollout trains Predictor + Decoder against exposure
        #    bias without adding extra non-SIGReg gradient pressure on Encoder.
        rollout_mse = torch.zeros((), device=z.device, dtype=torch.float32)
        rollout_ce = torch.zeros((), device=z.device, dtype=torch.float32)
        if self.training and cfg.rollout_weight > 0.0 and z_curr.size(1) >= 2:
            b_roll = min(b_act, max(1, int(round(B * cfg.rollout_batch_frac))))
            z_in_2 = torch.cat([z_curr[:b_roll, :1].detach(), z_pred[:b_roll, :-1].detach()], dim=1)
            z_pred_2 = self.predictor(z_in_2, action_eff[:b_roll].detach())
            rollout_mse = F.mse_loss(z_pred_2[:, 1:].float(), z_next[:b_roll, 1:].detach().float())
            if cfg.ce_weight > 0.0:
                logits_2 = self.decoder(z_pred_2)
                rollout_ce = F.cross_entropy(
                    logits_2[:, 1:].reshape(-1, cfg.vocab_size),
                    target_ids[:b_roll, 1:].reshape(-1),
                )

        total_loss = (
            (1.0 - cfg.sigreg_weight) * pred_loss
            + cfg.zero_mse_weight * zero_mse
            + cfg.sigreg_weight * sigreg_loss
            + eff_kl_weight * kl_loss
            + cfg.ce_weight * ce_loss
            + cfg.rollout_weight * ((1.0 - cfg.sigreg_weight) * rollout_mse + cfg.ce_weight * rollout_ce)
        )

        with torch.no_grad():
            pred_cos = F.cosine_similarity(z_pred.detach().float(), z_next.detach().float(), dim=-1).mean()
            metrics = {
                "total_loss": total_loss.detach(),
                "pred_mse": pred_loss.detach(),
                "zero_mse": zero_mse.detach(),
                "rollout_mse": rollout_mse.detach(),
                "rollout_ce": rollout_ce.detach(),
                "sigreg": sigreg_loss.detach(),
                "kl_loss": kl_loss.detach(),
                "kl_raw": kl_raw.detach(),
                "ce_loss": ce_loss.detach(),
                "pred_cos": pred_cos,
                "z_std": z.detach().float().std(),
                "z_bt_std": z.detach().float().std(dim=(0, 1)).mean(),
                "action_std": action_std.detach().mean(),
                "action_norm": action_mu.detach().norm(dim=-1).mean(),
            }
            if compute_decode_metrics:
                pred_ids = logits.detach().argmax(dim=-1)
                metrics["decode_acc"] = (pred_ids == target_ids).float().mean()
                # Also measure zero-action prior CE & accuracy (evaluates fluent a=0 world-model prior)
                z_pred_zero = self.predictor(z_curr, torch.zeros_like(action))
                logits_zero = self.decoder(z_pred_zero)
                metrics["ce_zero"] = F.cross_entropy(
                    logits_zero.reshape(-1, cfg.vocab_size),
                    target_ids.reshape(-1),
                ).detach()
                metrics["decode_acc_zero"] = (logits_zero.detach().argmax(dim=-1) == target_ids).float().mean()
            if return_outputs:
                metrics["z"] = z.detach()
                metrics["z_pred"] = z_pred.detach()
                metrics["logits"] = logits.detach()

        return total_loss, metrics


# Backwards-compatible alias
EmbeddingWorldModel = LatentWorldModel
