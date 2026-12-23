"""
Large Embedding World Model (LLWM) combining Nanochat GPT with
Large Embedding Transformers (LeT) and LeJEPA SIGReg.

Architecture:
1. Token Embedding Table (`wte`): Original Nanochat BPE token embedding table
   mapping discrete tokens into continuous embeddings e_t in R^D.
   No byte-level conv encoder/decoder and no discrete lm_head CE output layer.
2. ActionEncoder (Inverse Dynamics Model): Takes two consecutive detached token
   embeddings (sg(e_t), sg(e_{t+1})) and outputs a Gaussian latent action
   posterior q(a_t | e_t, e_{t+1}) regularized by KL divergence against N(0, I).
3. CausalEmbeddingTransformer (Main Body): Nanochat GPT-style causal Transformer
   (RoPE, QK-norm, GQA, sliding window, ReLU^2 MLP, resid/x0/smear/backout scalars)
   conditioned on the latent action a_t via Adaptive Layer Norm (AdaLN) at every
   block and final norm. Takes (e_t, a_t) causally and predicts the next token
   embedding e_hat_{t+1}. Supports differentiable functional KV-cache rollouts
   for latent-action planning.
4. Readout (outside the model & training loss, following LeT): Decodes predicted
   embeddings back to discrete tokens by nearest-neighbor lookup against `wte`.

Training Objective (ONLY 3 losses — NO stop-grad on MSE, NO cross-entropy loss):
  L = (1 - lambda_sigreg) * MSE(e_hat_{t+1}, e_{t+1})
      + lambda_sigreg * SIGReg(e)
      + lambda_kl * KL(q(a_t | e_t, e_{t+1}) || N(0, I))

References:
- Nanochat GPT: https://github.com/karpathy/nanochat
- Large Embedding Transformer (LeT): https://sihanxu.me/large-embedding-transformer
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
    sequence_len: int = 2048
    vocab_size: int = 32768

    # Main Nanochat GPT Transformer body
    n_layer: int = 12
    n_head: int = 6
    n_kv_head: int = 6
    n_embd: int = 768
    window_pattern: str = "SSSL"

    # Latent action (Inverse Dynamics Model) geometry
    action_dim: int = 32
    idm_hidden: Optional[int] = None

    # Loss hyperparameters (ONLY 3 losses: MSE + SIGReg + KL)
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

    # LeT embedding readout metric ("l2" is exact for MSE; "cosine" is also supported)
    readout_metric: str = "l2"

    def __post_init__(self):
        align = 64 if self.n_embd >= 256 else 32
        if self.idm_hidden is None or self.idm_hidden <= 0:
            self.idm_hidden = min(512, max(128, ((self.n_embd // 2) // align) * align))
        assert self.sigreg_num_knots >= 3 and self.sigreg_num_knots % 2 == 1, (
            f"sigreg_num_knots must be an odd integer >= 3 (got {self.sigreg_num_knots})"
        )
        assert 0.0 <= self.sigreg_weight < 1.0, (
            f"sigreg_weight must be in [0, 1) for LeJEPA (1 - lambda)*MSE + lambda*SIGReg (got {self.sigreg_weight})"
        )
        assert self.readout_metric in ("l2", "cosine"), (
            f"readout_metric must be 'l2' or 'cosine' (got {self.readout_metric!r})"
        )


@dataclass
class RolloutCache:
    """Functional differentiable cache for autoregressive embedding-space rollouts."""
    kv: list[tuple[torch.Tensor, torch.Tensor]]
    prev_x: torch.Tensor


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
    - Projects embeddings onto A in memory-bounded chunks (mathematically identical to full matmul).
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

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        """
        Args:
            e: Embeddings of shape (B, T, D) or (*, N, D).
        Returns:
            Scalar fp32 SIGReg test statistic (unweighted by lambda).
        """
        D = e.size(-1)
        device = e.device
        use_ddp = is_ddp_initialized()
        world_size = dist.get_world_size() if use_ddp else 1

        if e.ndim == 3:
            B, T, _ = e.shape
            total_n = B * T
            # Target global N_eff = local_g * world_size ≈ group_size (LeJEPA B=256 regime)
            target_local_g = max(1, self.group_size // world_size)
            local_g = min(total_n, max(B, target_local_g))
            num_g = max(1, total_n // local_g)
            use_n = num_g * local_g
            # Transpose to (T, B, D) first so each group spans across all B sequences cleanly
            x = e.transpose(0, 1).reshape(total_n, D)[:use_n].reshape(num_g, local_g, D).float()
        elif e.ndim == 2:
            x = e.unsqueeze(0).float()  # (1, N, D)
        else:
            # Arbitrary (*, N, D) -> flatten leading dims into groups
            N = e.size(-2)
            x = e.reshape(-1, N, D).float()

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
    Takes two consecutive token embeddings (e_t, e_{t+1}) and outputs a Gaussian
    latent action posterior q(a_t | e_t, e_{t+1}) = N(mu, std^2) with KL divergence
    against the standard normal prior N(0, I).

    Inputs are detached inside the action encoder so the KL term regularizes the
    action bottleneck rather than collapsing the token embedding table `wte`.
    """
    def __init__(self, config: WorldModelConfig):
        super().__init__()
        self.n_embd = config.n_embd
        self.action_dim = config.action_dim
        self.free_bits = config.kl_free_bits
        hidden = config.idm_hidden

        self.fc1 = Linear(2 * config.n_embd, hidden, bias=False)
        self.fc2 = Linear(hidden, hidden, bias=False)
        self.mu_head = Linear(hidden, config.action_dim, bias=False)
        self.logstd_head = Linear(hidden, config.action_dim, bias=False)

    def _encode_params(self, e_curr: torch.Tensor, e_next: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pair = torch.cat([e_curr.detach(), e_next.detach()], dim=-1)
        h = F.silu(norm(self.fc1(pair)))
        h = F.silu(norm(self.fc2(h)))
        mu = self.mu_head(h)
        logstd = self.logstd_head(h).clamp(-6.0, 2.0)
        return mu, logstd

    def encode_mean(self, e_curr: torch.Tensor, e_next: torch.Tensor) -> torch.Tensor:
        """Deterministic posterior mean action (used for context prefill during planning)."""
        mu, _ = self._encode_params(e_curr, e_next)
        return mu

    def forward(
        self,
        e_curr: torch.Tensor,
        e_next: torch.Tensor,
        sample: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logstd = self._encode_params(e_curr, e_next)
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
        if self.free_bits > 0.0:
            kl_loss = kl_per_dim.clamp(min=self.free_bits).sum(dim=-1).mean()
        else:
            kl_loss = kl_per_dim.sum(dim=-1).mean()
        kl_raw = kl_per_dim.sum(dim=-1).mean()
        return action, kl_loss, kl_raw, mu32, std32


# -----------------------------------------------------------------------------
# Nanochat Original GPT Transformer Body with AdaLN Action Conditioning

class WorldCausalSelfAttention(nn.Module):
    """
    Nanochat original Causal Self-Attention (RoPE, QK-norm * 1.2, GQA, FA3/SDPA)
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
    """Nanochat original ReLU^2 MLP."""
    def __init__(self, config: WorldModelConfig):
        super().__init__()
        self.c_fc = Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.relu(self.c_fc(x)).square())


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
    """Nanochat Transformer block conditioned on action via AdaLN."""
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


class CausalEmbeddingTransformer(nn.Module):
    """
    Nanochat GPT-style causal Transformer adapted for Large Embedding Prediction
    with Adaptive Layer Norm (AdaLN) action conditioning.

    Takes current token embedding sequence e_in (B, T, D) and actions a_in (B, T, D_a)
    and predicts the next token embeddings e_hat (B, T, D).
    """
    def __init__(self, config: WorldModelConfig):
        super().__init__()
        self.config = config
        self.window_sizes = self._compute_window_sizes(config)

        self.h = nn.ModuleList([WorldBlock(config, i) for i in range(config.n_layer)])
        self.final_ada = Linear(config.action_dim, 2 * config.n_embd, bias=False)
        self.pred_head = Linear(config.n_embd, config.n_embd, bias=False)

        # Nanochat original per-layer scalars, smear, and mid-layer backout
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))
        self.smear_gate = Linear(24, 1, bias=False)
        self.smear_lambda = nn.Parameter(torch.zeros(1))
        self.backout_lambda = nn.Parameter(0.2 * torch.ones(1))

        self.rotary_seq_len = config.sequence_len * 4
        head_dim = config.n_embd // config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @staticmethod
    def _compute_window_sizes(config: WorldModelConfig):
        pattern = config.window_pattern.upper()
        assert all(c in "SL" for c in pattern), f"Invalid window_pattern: {pattern}. Use only S and L."
        long_window = config.sequence_len
        short_window = max(64, -(-long_window // 4 // 128) * 128)
        char_to_window = {"L": (long_window, 0), "S": (short_window, 0)}
        window_sizes = [char_to_window[pattern[i % len(pattern)]] for i in range(config.n_layer)]
        window_sizes[-1] = (long_window, 0)
        return window_sizes

    def _precompute_rotary_embeddings(self, seq_len: int, head_dim: int, base: float = 100000.0, device=None):
        if device is None:
            device = self.pred_head.weight.device
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        cos = freqs.cos().to(COMPUTE_DTYPE)[None, :, None, :]
        sin = freqs.sin().to(COMPUTE_DTYPE)[None, :, None, :]
        return cos, sin

    def forward(
        self,
        e_in: torch.Tensor,
        a_in: torch.Tensor,
        cache: Optional[RolloutCache] = None,
        use_cache: bool = False,
    ):
        B, T, _ = e_in.shape
        past_kv = None if cache is None else cache.kv
        T0 = 0 if past_kv is None else past_kv[0][0].size(1)
        assert T0 + T <= self.cos.size(1), f"Sequence length {T0 + T} exceeds rotary cache {self.cos.size(1)}"
        cos_sin = (self.cos[:, T0:T0 + T], self.sin[:, T0:T0 + T])

        a = a_in.to(COMPUTE_DTYPE)
        x = norm(e_in.to(COMPUTE_DTYPE))
        x_last_pre_smear = x[:, -1:, :]

        # Nanochat smear: mix previous normalized embedding into current position
        if cache is None:
            if T > 1:
                gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :24]))
                x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
        else:
            prev_x = cache.prev_x
            if T == 1:
                gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, :, :24]))
                x = x + gate * prev_x
            else:
                x_prev_all = torch.cat([prev_x, x[:, :-1]], dim=1)
                gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, :, :24]))
                x = x + gate * x_prev_all

        x0 = x
        backout_layer = self.config.n_layer // 2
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
        e_pred = self.pred_head(x)

        if use_cache:
            return e_pred, RolloutCache(kv=new_kv, prev_x=x_last_pre_smear)
        return e_pred


# -----------------------------------------------------------------------------
# Full Large Embedding World Model

class EmbeddingWorldModel(nn.Module):
    """
    Nanochat + Large Embedding Transformer (LeT) + Latent-Action World Model.

    Forward flow:
      token_ids -> wte -> e (B, T+1, D)
      e_curr = e[:, :-1], e_next = e[:, 1:]
      a_t ~ ActionEncoder(sg(e_curr), sg(e_next))
      e_hat_{t+1} = CausalEmbeddingTransformer(e_curr, a_t)   [AdaLN conditioned]

    ONLY THREE LOSSES:
      1. MSE prediction loss (NO stop-grad on e_curr or e_next)
      2. SIGReg (LeJEPA Epps-Pulley sliced Gaussian regularizer, weight 0.05)
      3. KL divergence on action posterior (weight 5e-3)
    """
    def __init__(self, config: WorldModelConfig, pad_vocab_size_to: int = 64):
        super().__init__()
        self.config = config
        padded_vocab = ((config.vocab_size + pad_vocab_size_to - 1) // pad_vocab_size_to) * pad_vocab_size_to
        if padded_vocab != config.vocab_size:
            print0(f"Padding vocab_size from {config.vocab_size} to {padded_vocab} for efficiency")
        self.padded_vocab_size = padded_vocab

        self.wte = nn.Embedding(padded_vocab, config.n_embd)
        self.action_encoder = ActionEncoder(config)
        self.predictor = CausalEmbeddingTransformer(config)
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
        # 1. Token embedding table initialized to N(0, I) to match SIGReg's isotropic Gaussian target
        nn.init.normal_(self.wte.weight, mean=0.0, std=1.0)

        # 2. Action Encoder (IDM)
        s_idm = (3.0 ** 0.5) * (self.config.idm_hidden ** -0.5)
        nn.init.uniform_(self.action_encoder.fc1.weight, -s_idm, s_idm)
        nn.init.uniform_(self.action_encoder.fc2.weight, -s_idm, s_idm)
        nn.init.normal_(self.action_encoder.mu_head.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.action_encoder.logstd_head.weight, mean=0.0, std=0.02)

        # 3. Main Transformer Body (Nanochat original init scheme + near-zero AdaLN init)
        n_embd = self.config.n_embd
        s = (3.0 ** 0.5) * (n_embd ** -0.5)
        nn.init.normal_(self.predictor.pred_head.weight, mean=0.0, std=0.02)

        for block in self.predictor.h:
            nn.init.uniform_(block.attn.c_q.weight, -s, s)
            nn.init.uniform_(block.attn.c_k.weight, -s, s)
            nn.init.uniform_(block.attn.c_v.weight, -s, s)
            nn.init.zeros_(block.attn.c_proj.weight)
            nn.init.uniform_(block.mlp.c_fc.weight, -s * 0.4, s * 0.4)
            nn.init.zeros_(block.mlp.c_proj.weight)
            # Near-zero AdaLN init: starts near identity while giving clean gradients to ActionEncoder
            nn.init.normal_(block.ada.proj.weight, mean=0.0, std=1e-3)
        nn.init.normal_(self.predictor.final_ada.weight, mean=0.0, std=1e-3)

        n_layer = self.config.n_layer
        for i in range(n_layer):
            self.predictor.resid_lambdas.data[i] = 1.15 - (0.10 * i / max(n_layer - 1, 1))
            self.predictor.x0_lambdas.data[i] = 0.20 - (0.15 * i / max(n_layer - 1, 1))
        nn.init.zeros_(self.predictor.smear_lambda)
        nn.init.constant_(self.predictor.backout_lambda, 0.2)
        nn.init.uniform_(self.predictor.smear_gate.weight, 0.0, 0.02)

        device = self.wte.weight.device
        head_dim = self.config.n_embd // self.config.n_head
        cos, sin = self.predictor._precompute_rotary_embeddings(
            self.predictor.rotary_seq_len, head_dim, device=device
        )
        self.predictor.cos = cos
        self.predictor.sin = sin

        # 4. SIGReg quadrature buffers
        self.sigreg.reset_buffers(device=device)

        # Cast embeddings to COMPUTE_DTYPE (except fp16 where GradScaler expects fp32)
        if COMPUTE_DTYPE != torch.float16:
            self.wte.to(dtype=COMPUTE_DTYPE)

    def get_device(self) -> torch.device:
        return self.wte.weight.device

    def num_scaling_params(self) -> dict[str, int]:
        wte_params = sum(p.numel() for p in self.wte.parameters())
        action_params = sum(p.numel() for p in self.action_encoder.parameters())
        transformer_matrices = sum(
            p.numel()
            for block in self.predictor.h
            for p in (*block.attn.parameters(), *block.mlp.parameters())
        )
        transformer_ada = (
            sum(p.numel() for block in self.predictor.h for p in block.ada.parameters())
            + sum(p.numel() for p in self.predictor.final_ada.parameters())
        )
        pred_head = sum(p.numel() for p in self.predictor.pred_head.parameters())
        scalars = (
            self.predictor.resid_lambdas.numel()
            + self.predictor.x0_lambdas.numel()
            + self.predictor.smear_gate.weight.numel()
            + self.predictor.smear_lambda.numel()
            + self.predictor.backout_lambda.numel()
        )
        transformer_total = transformer_matrices + transformer_ada + pred_head + scalars
        total = wte_params + action_params + transformer_total
        assert total == sum(p.numel() for p in self.parameters()), "Parameter count mismatch"
        return {
            "wte": wte_params,
            "action_encoder": action_params,
            "transformer_matrices": transformer_matrices,
            "transformer_ada": transformer_ada,
            "pred_head": pred_head,
            "scalars": scalars,
            "transformer_total": transformer_total,
            "total": total,
        }

    def estimate_flops(self) -> float:
        """Estimated training FLOPs (fwd+bwd) per token for the Transformer + ActionEncoder."""
        h = self.config.n_head
        q = self.config.n_embd // self.config.n_head
        t = self.config.sequence_len
        attn_flops = 0
        for window, _ in self.predictor.window_sizes:
            eff_seq = t if window < 0 else min(window, t)
            attn_flops += 12 * h * q * eff_seq
        matmul_params = sum(m.weight.numel() for m in self.modules() if isinstance(m, Linear))
        return float(6 * matmul_params + attn_flops)

    def setup_optimizer(
        self,
        matrix_lr: float = 0.02,
        embedding_lr: float = 0.005,
        action_lr: float = 0.002,
        head_lr: float = 0.004,
        scalar_lr: float = 0.5,
        weight_decay: float = 0.05,
    ) -> MuonAdamW:
        """
        Configure Nanochat's MuonAdamW optimizer:
        - Main Transformer 2D block matrices (attn + mlp) -> Muon (stacked by shape)
        - Token embeddings `wte`, ActionEncoder, AdaLN, pred_head, scalars -> AdamW
        """
        model_dim = self.config.n_embd
        dmodel_lr_scale = (model_dim / 768) ** -0.5
        print0(f"Scaling AdamW LRs by (d_model/768)^-0.5 = {dmodel_lr_scale:.6f}")

        matrix_params = [
            p
            for block in self.predictor.h
            for p in (*block.attn.parameters(), *block.mlp.parameters())
        ]
        ada_params = [
            p for block in self.predictor.h for p in block.ada.parameters()
        ] + list(self.predictor.final_ada.parameters())
        head_params = list(self.predictor.pred_head.parameters())
        wte_params = list(self.wte.parameters())
        action_params = list(self.action_encoder.parameters())
        resid_params = [self.predictor.resid_lambdas]
        x0_params = [self.predictor.x0_lambdas]
        smear_params = [
            self.predictor.smear_gate.weight,
            self.predictor.smear_lambda,
            self.predictor.backout_lambda,
        ]

        total_grouped = (
            len(matrix_params) + len(ada_params) + len(head_params) + len(wte_params)
            + len(action_params) + len(resid_params) + len(x0_params) + len(smear_params)
        )
        assert total_grouped == len(list(self.parameters())), "Optimizer parameter grouping mismatch"

        param_groups = [
            # wte is regulated to N(0, I) by SIGReg (weight_decay=0 avoids fighting SIGReg's variance)
            dict(kind="adamw", params=wte_params, lr=embedding_lr * dmodel_lr_scale, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.0),
            dict(kind="adamw", params=action_params, lr=action_lr * dmodel_lr_scale, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.01),
            dict(kind="adamw", params=ada_params, lr=head_lr * dmodel_lr_scale, betas=(0.8, 0.96), eps=1e-10, weight_decay=0.01),
            dict(kind="adamw", params=head_params, lr=head_lr * dmodel_lr_scale, betas=(0.8, 0.96), eps=1e-10, weight_decay=0.01),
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
        """Map discrete token IDs (B, T) -> continuous embeddings (B, T, D) via `wte`."""
        return self.wte(token_ids).to(COMPUTE_DTYPE)

    @torch.no_grad()
    def readout(
        self,
        e_seq: torch.Tensor,
        metric: Optional[str] = None,
        chunk_size: int = 512,
    ) -> torch.Tensor:
        """
        Large Embedding Transformer (LeT) text readout (outside the model & loss):
        Finds the closest token in `wte.weight[:vocab_size]` for every embedding vector.

        Args:
            e_seq: Tensor of shape (..., D).
            metric: 'l2' (negative squared Euclidean distance, exact for MSE) or 'cosine'.
            chunk_size: Number of positions scored per matmul chunk to bound VRAM.
        Returns:
            LongTensor of token IDs with shape e_seq.shape[:-1].
        """
        use_metric = self.config.readout_metric if metric is None else metric
        orig_shape = e_seq.shape[:-1]
        D = e_seq.size(-1)
        flat = e_seq.reshape(-1, D).float()
        w = self.wte.weight[:self.config.vocab_size].detach().float()  # (V, D)

        if use_metric == "cosine":
            w_norm = F.normalize(w, dim=-1, eps=1e-8)
            out_ids = []
            for start in range(0, flat.size(0), chunk_size):
                q = F.normalize(flat[start:start + chunk_size], dim=-1, eps=1e-8)
                scores = q @ w_norm.t()
                out_ids.append(scores.argmax(dim=-1))
            return torch.cat(out_ids, dim=0).reshape(orig_shape)
        elif use_metric == "l2":
            # argmin_v ||q - w_v||^2  ==  argmax_v (2 q . w_v - ||w_v||^2)
            w_sq = w.square().sum(dim=-1)  # (V,)
            out_ids = []
            for start in range(0, flat.size(0), chunk_size):
                q = flat[start:start + chunk_size]
                scores = 2.0 * (q @ w.t()) - w_sq.unsqueeze(0)
                out_ids.append(scores.argmax(dim=-1))
            return torch.cat(out_ids, dim=0).reshape(orig_shape)
        else:
            raise ValueError(f"Unknown readout metric: {use_metric!r}")

    def forward(
        self,
        token_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        kl_weight: Optional[float] = None,
        sample_action: bool = True,
        compute_readout_metrics: bool = False,
        return_outputs: bool = False,
    ):
        """
        Full training/evaluation forward pass with ONLY 3 losses: MSE + SIGReg + KL.

        Supports either:
          - Nanochat dataloader convention: `model(x, y)` where x=(B, T), y=(B, T) shifted by +1.
          - Single sequence convention: `model(seq_ids)` where seq_ids=(B, T_full), T_full >= 2.

        NO stop-gradient is applied to MSE targets (SIGReg prevents collapse).
        """
        cfg = self.config
        eff_kl_weight = cfg.kl_weight if kl_weight is None else float(kl_weight)

        if targets is not None:
            # Reconstruct contiguous (B, T+1) sequence when targets is x shifted by +1
            # (or embed x and targets directly if arbitrary target alignment)
            full_ids = torch.cat([token_ids, targets[:, -1:]], dim=1)
            e = self.encode(full_ids)  # (B, T+1, D)
            e_curr = e[:, :-1]         # (B, T, D)
            e_next = e[:, 1:]          # (B, T, D)
            target_ids = targets
        else:
            assert token_ids.size(1) >= 2, f"Need at least 2 tokens (got {token_ids.size(1)})"
            e = self.encode(token_ids)  # (B, T_full, D)
            e_curr = e[:, :-1]          # (B, T_full-1, D)
            e_next = e[:, 1:]           # (B, T_full-1, D)
            target_ids = token_ids[:, 1:]

        # 1. SIGReg on token embeddings (LeJEPA isotropic Gaussian regularizer, no stop-grad)
        if cfg.sigreg_weight > 0.0:
            sigreg_loss = self.sigreg(e)
        else:
            sigreg_loss = torch.zeros((), device=e.device, dtype=torch.float32)

        # 2. Action Encoder on consecutive embeddings (e_t, e_{t+1})
        action, kl_loss, kl_raw, action_mu, action_std = self.action_encoder(
            e_curr, e_next, sample=sample_action
        )

        # 3. Main Transformer predicts next embedding e_hat_{t+1} from (e_t, a_t) via AdaLN
        e_pred = self.predictor(e_curr, action)  # (B, T, D)

        # 4. MSE next-embedding prediction loss in fp32 (NO stop-gradient on e_next)
        pred_loss = F.mse_loss(e_pred.float(), e_next.float())

        # ONLY 3 losses: LeJEPA (1 - lambda)*MSE + lambda*SIGReg + kl_weight*KL
        total_loss = (
            (1.0 - cfg.sigreg_weight) * pred_loss
            + cfg.sigreg_weight * sigreg_loss
            + eff_kl_weight * kl_loss
        )

        with torch.no_grad():
            pred_cos = F.cosine_similarity(e_pred.detach().float(), e_next.detach().float(), dim=-1).mean()
            metrics = {
                "total_loss": total_loss.detach(),
                "pred_mse": pred_loss.detach(),
                "sigreg": sigreg_loss.detach(),
                "kl_loss": kl_loss.detach(),
                "kl_raw": kl_raw.detach(),
                "pred_cos": pred_cos,
                "z_std": e.detach().float().std(),
                "z_bt_std": e.detach().float().std(dim=(0, 1)).mean(),
                "action_std": action_std.detach().mean(),
                "action_norm": action_mu.detach().norm(dim=-1).mean(),
            }
            if compute_readout_metrics:
                pred_ids = self.readout(e_pred.detach())
                metrics["readout_acc"] = (pred_ids == target_ids).float().mean()
            if return_outputs:
                metrics["e"] = e.detach()
                metrics["e_pred"] = e_pred.detach()

        return total_loss, metrics
