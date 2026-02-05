# esikai.py --------------------------------------------------------------
# Extended Slim Invertible Koopman Auto-Encoder (eSIKAE) + Forecasting Upgrade
# ----------------------------------------------------------------------
# Option A IMPLEMENTED (for ETT/ECL/Traffic/Weather/ILI/...):
#   Block-diagonal (per group) Koopman dynamics + low-rank GLOBAL coupling
#
# SPEED UPDATE (GPU-friendly):
#   - Cache K = expm(A*dt) ONCE per rollout (per group x expert)
#   - Vectorize expert application with einsum (no expert loop)
#   - Vectorize group updates with einsum (no group loop inside horizon loop)
#   - Compute beta once per rollout
#
# AMP/NaN FIX (best-practice, minimal, does NOT change the model structure):
#   - RealNVP: clamp sig + exp() in fp32 (prevents fp16 overflow)
#   - matrix_exp: always compute in fp32 (prevents fp16 NaNs)
#   - RevIN stats: mean/std in fp32
#   - NLL: compute in fp32 + clamp final log_sigma
#
# LOSS SCALE FIX (the important one):
#   - Compute Gaussian NLL in RevIN-normalized space (stable scale)
#   - Still return mu/log_sigma in original scale for evaluation
# ----------------------------------------------------------------------

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.multivariate_normal import MultivariateNormal


# -----------------------------
# Numeric safety constants
# -----------------------------
_SIG_CLAMP = 7.0                 # for RNVP exp(sig) safety (AMP)
_LOGSIGMA_CLAMP = (-15.0, 10.0)  # generic clamp for log_sigma in NLL
_MIN_REVIN_STD = 1e-3            # avoid tiny std -> exploding normalized targets


# ======================================================================
# Inline AIKAE flows (so you DON'T need: AIKAE.models.NICE / RealNVP)
# ======================================================================

class NICE(nn.Module):
    def __init__(self, d, k, hidden, base_dist, even_odd=False):
        super().__init__()
        self.d, self.k = d, k
        self.net = nn.Sequential(
            nn.Linear(k, hidden),
            nn.LeakyReLU(),
            nn.Linear(hidden, d - k),
        )
        self.base_dist = base_dist
        self.even_odd = even_odd

    def forward(self, x, flip=False):
        if not self.even_odd:
            x1, x2 = x[:, : x.shape[1] // 2], x[:, x.shape[1] // 2 :]
        else:
            x1, x2 = x[:, ::2], x[:, 1::2]

        if flip:
            x2, x1 = x1, x2

        z1, z2 = x1, x2 + self.net(x1)

        if flip:
            z2, z1 = z1, z2

        z_hat = torch.cat([z1, z2], dim=-1)
        return z_hat, 1  # constant

    def inverse(self, z, flip=False):
        if not self.even_odd:
            z1, z2 = z[:, : z.shape[1] // 2], z[:, z.shape[1] // 2 :]
        else:
            z1, z2 = z[:, ::2], z[:, 1::2]

        if flip:
            z2, z1 = z1, z2

        x1 = z1
        x2 = z2 - self.net(z1)

        if flip:
            x2, x1 = x1, x2

        if not self.even_odd:
            return torch.cat([x1, x2], -1)
        else:
            temp1 = torch.zeros_like(torch.cat([x1, x2], -1))
            temp2 = torch.zeros_like(torch.cat([x1, x2], -1))
            temp1[:, ::2] = x1
            temp2[:, 1::2] = x2
            return temp1 + temp2


class stacked_NICE(nn.Module):
    def __init__(self, d, k, hidden, n, base_dist, even_odd=False):
        super().__init__()
        self.bijectors = nn.ModuleList(
            [
                NICE(
                    d,
                    k + ((i % 2) * (d % 2)),
                    hidden=hidden,
                    base_dist=base_dist,
                    even_odd=even_odd,
                )
                for i in range(n)
            ]
        )
        self.flips = [True if i % 2 else False for i in range(n)]
        self.base_dist = base_dist

    def forward(self, x):
        for bijector, f in zip(self.bijectors, self.flips):
            x, _ = bijector(x, flip=f)
        return x, torch.zeros_like(x[:, 0])

    def inverse(self, z):
        for bijector, f in zip(reversed(self.bijectors), reversed(self.flips)):
            z = bijector.inverse(z, flip=f)
        return z


class R_NVP(nn.Module):
    def __init__(self, d, k, hidden, base_dist, even_odd=False):
        super().__init__()
        self.d, self.k = d, k
        self.base_dist = base_dist
        self.even_odd = even_odd

        self.sig_net = nn.Sequential(
            nn.Linear(k, hidden),
            nn.LeakyReLU(),
            nn.Linear(hidden, d - k),
        )
        self.mu_net = nn.Sequential(
            nn.Linear(k, hidden),
            nn.LeakyReLU(),
            nn.Linear(hidden, d - k),
        )

    def forward(self, x, flip=False):
        if not self.even_odd:
            x1, x2 = x[:, : x.shape[1] // 2], x[:, x.shape[1] // 2 :]
        else:
            x1, x2 = x[:, ::2], x[:, 1::2]

        if flip:
            x2, x1 = x1, x2

        sig = self.sig_net(x1)
        sig = sig.clamp(-_SIG_CLAMP, _SIG_CLAMP)
        scale = torch.exp(sig.float()).to(sig.dtype)  # exp in fp32 -> back

        mu = self.mu_net(x1)
        z1, z2 = x1, x2 * scale + mu

        if flip:
            z2, z1 = z1, z2

        z_hat = torch.cat([z1, z2], dim=-1)
        log_jacob = sig.sum(-1)
        return z_hat, log_jacob

    def inverse(self, Z, flip=False):
        if not self.even_odd:
            z1, z2 = Z[:, : Z.shape[1] // 2], Z[:, Z.shape[1] // 2 :]
        else:
            z1, z2 = Z[:, ::2], Z[:, 1::2]

        if flip:
            z2, z1 = z1, z2

        x1 = z1
        sig = self.sig_net(z1)
        sig = sig.clamp(-_SIG_CLAMP, _SIG_CLAMP)
        inv_scale = torch.exp((-sig).float()).to(sig.dtype)  # exp in fp32 -> back

        mu = self.mu_net(z1)
        x2 = (z2 - mu) * inv_scale

        if flip:
            x2, x1 = x1, x2

        if not self.even_odd:
            return torch.cat([x1, x2], -1)
        else:
            temp1 = torch.zeros_like(torch.cat([x1, x2], -1))
            temp2 = torch.zeros_like(torch.cat([x1, x2], -1))
            temp1[:, ::2] = x1
            temp2[:, 1::2] = x2
            return temp1 + temp2


class stacked_NVP(nn.Module):
    """
    Correct is: `x, lj = bijector(x, flip=f)` and similarly in inverse.
    """
    def __init__(self, d, k, hidden, n, base_dist, even_odd=False):
        super().__init__()
        self.bijectors = nn.ModuleList(
            [
                R_NVP(
                    d,
                    k + ((i % 2) * (d % 2)),
                    hidden=hidden,
                    base_dist=base_dist,
                    even_odd=even_odd,
                )
                for i in range(n)
            ]
        )
        self.flips = [True if i % 2 else False for i in range(n)]
        self.base_dist = base_dist

    def forward(self, x):
        log_jacobs = []
        for bijector, f in zip(self.bijectors, self.flips):
            x, lj = bijector(x, flip=f)
            log_jacobs.append(lj)
        return x, sum(log_jacobs)

    def inverse(self, z):
        for bijector, f in zip(reversed(self.bijectors), reversed(self.flips)):
            z = bijector.inverse(z, flip=f)
        return z


# ======================================================================
# Original Koopman modules (one-step vector model)
# ======================================================================

class LowRankK(nn.Module):
    """Low-rank Koopman operator with rank r ≪ d."""
    def __init__(self, d: int, r: int = 16, orthogonal_init: bool = False):
        super().__init__()
        self.d, self.r = d, r
        self.U = nn.Parameter(torch.randn(d, r) / math.sqrt(d))
        self.V = nn.Parameter(torch.randn(d, r) / math.sqrt(d))
        if orthogonal_init:
            with torch.no_grad():
                q, _ = torch.linalg.qr(torch.randn(d, r))
                self.U.copy_(q)
                q, _ = torch.linalg.qr(torch.randn(d, r))
                self.V.copy_(q)

    def mat(self, detach: bool = True) -> torch.Tensor:
        M = self.U @ self.V.T
        return M.detach() if detach else M

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        K = self.mat(detach=False)
        return z @ K.T

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        K = self.mat(detach=False)
        K_inv = torch.linalg.pinv(K)
        return z @ K_inv.T


class AlphaGate(nn.Module):
    """Adaptive blend coefficient α ∈ (0, 1)."""
    def __init__(self, d: int, mode: str = "scalar"):
        super().__init__()
        mode = mode.lower()
        if mode not in {"scalar", "state"}:
            raise ValueError("mode must be 'scalar' or 'state'")
        self.mode = mode
        if mode == "scalar":
            self.logit_alpha = nn.Parameter(torch.zeros(()))
        else:
            self.w = nn.Parameter(torch.randn(d) / math.sqrt(d))
            self.b = nn.Parameter(torch.zeros(()))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if self.mode == "scalar":
            alpha = torch.sigmoid(self.logit_alpha)
            return alpha.expand(z.shape[0], 1)
        alpha = torch.sigmoid(z @ self.w + self.b)
        return alpha.unsqueeze(-1)


class ResidualLowRankK(nn.Module):
    """z_{t+1} = (1-α)·z_t + α·Kz_t"""
    def __init__(self, d: int, r: int = 16, gate_mode: str = "scalar", orthogonal_init: bool = False):
        super().__init__()
        self.core = LowRankK(d, r, orthogonal_init)
        self.gate = AlphaGate(d, mode=gate_mode)
        self.d = d

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        alpha = self.gate(z)
        return (1 - alpha) * z + alpha * self.core(z)

    def stability_reg_loss(self, rho0: float = 1.0, n_power_iters: int = 5) -> torch.Tensor:
        if self.gate.mode != "scalar":
            return torch.tensor(0.0, device=self.core.U.device)
        alpha = torch.sigmoid(self.gate.logit_alpha)
        K = self.core.mat(detach=False)
        d = K.shape[0]
        I = torch.eye(d, device=K.device, dtype=K.dtype)
        M = (1.0 - alpha) * I + alpha * K

        v = torch.randn(d, device=M.device, dtype=M.dtype)
        v = v / (v.norm() + 1e-9)
        for _ in range(n_power_iters):
            v = M.T @ (M @ v)
            v = v / (v.norm() + 1e-9)

        r = (M @ v).norm()
        excess = torch.clamp(r - rho0, min=0.0)
        return excess ** 2


class eSIKAE_OneStep(nn.Module):
    """Extended Slim Invertible Koopman Auto-Encoder (one-step vector model)."""
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        n_layers_encoder: int = 3,
        rank: int = 16,
        residual: bool | str = "scalar",
        share_coup: bool = True,
        even_odd: bool = False,
        flow: str = "RNVP",
        device: str = "cpu",
        positive_nonlin=torch.abs,
        bounded: bool = False,
        use_latent_residual: bool = True,
        residual_hidden_dim: int | None = None,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = input_dim
        self.device = device
        self.positive_nonlin = positive_nonlin
        self.bounded = bounded
        self.use_latent_residual = use_latent_residual

        base_dist = MultivariateNormal(torch.zeros(self.latent_dim), torch.eye(self.latent_dim))
        Flow = stacked_NVP if flow.upper() == "RNVP" else stacked_NICE

        self.invertible_encoder = Flow(
            input_dim,
            input_dim // 2,
            hidden=hidden_dim,
            n=n_layers_encoder,
            base_dist=base_dist,
            even_odd=even_odd,
        ).to(device)

        if share_coup:
            attr = "coupling" if hasattr(self.invertible_encoder, "coupling") else "bijectors"
            blocks = getattr(self.invertible_encoder, attr)
            shared = blocks[0]
            setattr(self.invertible_encoder, attr, nn.ModuleList([shared] * n_layers_encoder))

        if residual:
            mode = residual if isinstance(residual, str) else "scalar"
            self.K = ResidualLowRankK(self.latent_dim, rank, mode).to(device)
        else:
            self.K = LowRankK(self.latent_dim, rank).to(device)

        if self.use_latent_residual:
            h = residual_hidden_dim or self.latent_dim
            self.residual_head = nn.Sequential(
                nn.Linear(self.latent_dim, h),
                nn.ReLU(),
                nn.Linear(h, self.latent_dim),
            )
            nn.init.zeros_(self.residual_head[-1].weight)
            nn.init.zeros_(self.residual_head[-1].bias)
        else:
            self.residual_head = None

        self._base_dist = base_dist

    def _apply_latent_residual(self, z: torch.Tensor) -> torch.Tensor:
        if (not self.use_latent_residual) or (self.residual_head is None):
            return z
        return z + self.residual_head(z)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z, _ = self.invertible_encoder(x)
        return z

    def decode(self, z: torch.Tensor, use_residual: bool = True) -> torch.Tensor:
        if use_residual:
            z = self._apply_latent_residual(z)
        return self.invertible_encoder.inverse(z)

    def sample_decode(self, z: torch.Tensor, n_samples: int = 20) -> torch.Tensor:
        x_samples = []
        B = z.shape[0]
        for _ in range(n_samples):
            noise = self._base_dist.sample(torch.Size([B])).to(z.device)
            z_noisy = z + noise
            z_noisy = self._apply_latent_residual(z_noisy)
            x_samples.append(self.invertible_encoder.inverse(z_noisy))
        return torch.stack(x_samples, 0)

    def one_step_ahead(self, z: torch.Tensor) -> torch.Tensor:
        return self.K(z)

    def forward(self, x: torch.Tensor):
        z = self.encode(x)
        z_next = self.one_step_ahead(z)
        x_next = self.decode(z_next, use_residual=True)
        return x_next, z, z_next

    def stability_reg_loss(self, rho0: float = 1.0, n_power_iters: int = 5) -> torch.Tensor:
        if hasattr(self.K, "stability_reg_loss"):
            return self.K.stability_reg_loss(rho0=rho0, n_power_iters=n_power_iters)
        return torch.tensor(0.0, device=self.device)


# ======================================================================
# Forecasting-native utilities (RevIN, patchify, probabilistic loss)
# ======================================================================

class RevIN(nn.Module):
    """Reversible Instance Normalization for TS. x: (B,L,C)"""
    def __init__(self, num_channels: int, affine: bool = True, eps: float = 1e-5):
        super().__init__()
        self.num_channels = num_channels
        self.affine = affine
        self.eps = eps
        if affine:
            self.gamma = nn.Parameter(torch.ones(1, 1, num_channels))
            self.beta = nn.Parameter(torch.zeros(1, 1, num_channels))
        else:
            self.register_parameter("gamma", None)
            self.register_parameter("beta", None)

        self._last_mean = None
        self._last_std = None

    def forward(self, x: torch.Tensor, mode: str = "norm") -> torch.Tensor:
        if mode == "norm":
            # stats in fp32 for AMP safety
            x32 = x.float()
            mean = x32.mean(dim=1, keepdim=True)
            std = x32.std(dim=1, keepdim=True).clamp_min(self.eps)
            self._last_mean = mean.detach()
            self._last_std = std.detach()

            x_hat = (x32 - mean) / std
            x_hat = x_hat.to(x.dtype)
            if self.affine:
                x_hat = x_hat * self.gamma + self.beta
            return x_hat

        elif mode == "denorm":
            if self._last_mean is None or self._last_std is None:
                raise RuntimeError("RevIN denorm called before norm.")

            x_hat = x
            if self.affine:
                x_hat = (x_hat - self.beta) / (self.gamma + self.eps)

            mean = self._last_mean
            std = self._last_std
            y = x_hat.float() * std + mean
            return y.to(x.dtype)

        else:
            raise ValueError("mode must be 'norm' or 'denorm'")


def patchify_nonoverlap(x: torch.Tensor, patch_len: int, pad: bool = True) -> Tuple[torch.Tensor, int]:
    """
    x: (B,L,C) -> patches: (B,C,N,P), stride=P.
    Pad left with first timestep if needed.
    """
    B, L, C = x.shape
    P = patch_len
    if L % P != 0:
        if not pad:
            raise ValueError(f"context_len {L} must be divisible by patch_len {P} when pad=False.")
        pad_len = P - (L % P)
        left = x[:, :1, :].expand(B, pad_len, C)
        x = torch.cat([left, x], dim=1)
        L = L + pad_len
    else:
        pad_len = 0

    N = L // P
    patches = x.view(B, N, P, C).permute(0, 3, 1, 2).contiguous()  # (B,C,N,P)
    return patches, pad_len


def unpatchify_nonoverlap(patches: torch.Tensor, pad_len: int) -> torch.Tensor:
    """patches: (B,C,N,P) -> x: (B,L,C)"""
    B, C, N, P = patches.shape
    x = patches.permute(0, 2, 3, 1).contiguous().view(B, N * P, C)
    if pad_len > 0:
        x = x[:, pad_len:, :]
    return x


def gaussian_nll(y: torch.Tensor, mu: torch.Tensor, log_sigma: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    # NLL in fp32 to avoid AMP overflow/underflow
    y32 = y.float()
    mu32 = mu.float()
    ls32 = log_sigma.float().clamp(_LOGSIGMA_CLAMP[0], _LOGSIGMA_CLAMP[1])
    sigma = torch.exp(ls32).clamp_min(eps)
    return (0.5 * math.log(2 * math.pi) + ls32 + 0.5 * ((y32 - mu32) / sigma) ** 2).mean()


def gaussian_kl(mu_t, log_sigma_t, mu_s, log_sigma_s) -> torch.Tensor:
    mt = mu_t.float()
    ms = mu_s.float()
    lt = log_sigma_t.float().clamp(_LOGSIGMA_CLAMP[0], _LOGSIGMA_CLAMP[1])
    ls = log_sigma_s.float().clamp(_LOGSIGMA_CLAMP[0], _LOGSIGMA_CLAMP[1])
    sigma_t2 = torch.exp(2 * lt)
    sigma_s2 = torch.exp(2 * ls)
    kl = (ls - lt) + (sigma_t2 + (mt - ms) ** 2) / (2 * sigma_s2) - 0.5
    return kl.mean()


# ======================================================================
# Patch + var-token mixing blocks
# ======================================================================

class TokenMLPMixer(nn.Module):
    def __init__(self, d_model: int, mlp_ratio: float = 2.0, dropout: float = 0.0):
        super().__init__()
        hidden = int(d_model * mlp_ratio)
        self.fc1 = nn.Linear(d_model, hidden)
        self.fc2 = nn.Linear(hidden, d_model)
        self.drop = nn.Dropout(dropout)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.drop(self.act(self.fc1(x))))


class SelfAttnBlock(nn.Module):
    """Transformer-ish block. Input: (B,T,D)"""
    def __init__(self, d_model: int, n_heads: int = 4, mlp_ratio: float = 2.0, dropout: float = 0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = TokenMLPMixer(d_model, mlp_ratio=mlp_ratio, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop(a)
        x = x + self.drop(self.mlp(self.ln2(x)))
        return x


class AttentionPool(nn.Module):
    """tokens: (B,T,D) -> (B,D)"""
    def __init__(self, d_model: int):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, 1, d_model) / math.sqrt(d_model))
        self.ln = nn.LayerNorm(d_model)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        B, T, D = tokens.shape
        q = self.q.expand(B, 1, D)
        k = self.ln(tokens)
        attn = torch.softmax((q * k).sum(-1, keepdim=True) / math.sqrt(D), dim=1)  # (B,T,1)
        return (attn * tokens).sum(dim=1)


# ======================================================================
# Stable CT Koopman experts + MoE gate (SPEED UPDATED + AMP SAFE)
# ======================================================================

class StableCTKoopmanExpert(nn.Module):
    """
    Continuous-time stable dynamics:
      A = S - diag(softplus(d)), S skew-symmetric
      K = expm(A * dt)
    """
    def __init__(self, d: int):
        super().__init__()
        self.d = d
        self.M = nn.Parameter(torch.randn(d, d) / math.sqrt(d))
        self.diag_raw = nn.Parameter(torch.zeros(d))

    def A(self) -> torch.Tensor:
        S = self.M - self.M.T
        damp = F.softplus(self.diag_raw)
        return S - torch.diag(damp)

    def K(self, dt: float = 1.0, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        # matrix_exp is fragile in fp16 -> ALWAYS compute in fp32
        if out_dtype is None:
            out_dtype = self.M.dtype

        with torch.cuda.amp.autocast(enabled=False):
            A32 = self.A().float()
            K32 = torch.matrix_exp(A32 * float(dt))

        return K32.to(out_dtype)


class MoEStableKoopman(nn.Module):
    """
    z_{t+1} = sum_i w_i(z0) * (z_t @ K_i^T)
    """
    def __init__(self, d: int, n_experts: int = 4, gate_hidden: int = 128, dropout: float = 0.0):
        super().__init__()
        self.d = d
        self.n_experts = n_experts
        self.experts = nn.ModuleList([StableCTKoopmanExpert(d) for _ in range(n_experts)])
        self.gate = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, gate_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gate_hidden, n_experts),
        )

    def gate_weights(self, z0: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.gate(z0), dim=-1)  # (B,M)

    def precompute_Ks(self, dt: float = 1.0, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        Ks = torch.stack([expi.K(dt=dt, out_dtype=out_dtype) for expi in self.experts], dim=0)  # (M,d,d)
        return Ks

    def one_step_from_KsT(self, z: torch.Tensor, w: torch.Tensor, KsT: torch.Tensor) -> torch.Tensor:
        Z = torch.einsum("bd,mdk->bmk", z, KsT)  # (B,M,d)
        return (w.unsqueeze(-1) * Z).sum(dim=1)

    def rollout(self, z0: torch.Tensor, steps: int, dt: float = 1.0) -> torch.Tensor:
        w = self.gate_weights(z0)  # (B,M)
        KsT = self.precompute_Ks(dt=dt, out_dtype=z0.dtype).transpose(-1, -2)  # (M,d,d)
        z = z0
        zs = []
        for _ in range(steps):
            z = self.one_step_from_KsT(z, w, KsT)
            zs.append(z)
        return torch.stack(zs, dim=1)  # (B,H,d)


# ======================================================================
# OPTION A: BlockDiag (per group) MoE Koopman + Low-rank GLOBAL coupling
# ======================================================================

def default_groups(n_vars: int, n_groups: int) -> List[List[int]]:
    """Contiguous, roughly-equal partition of variables into groups."""
    n_groups = max(1, min(n_groups, n_vars))
    base = n_vars // n_groups
    rem = n_vars % n_groups
    groups = []
    start = 0
    for g in range(n_groups):
        size = base + (1 if g < rem else 0)
        idx = list(range(start, start + size))
        groups.append(idx)
        start += size
    return groups


class BlockDiagMoEStableKoopmanLowRankGlobal(nn.Module):
    """
    z in R^{G*D}.

    Step:
      z_block_next = blockdiag(K_g)(z)
      z_next = z_block_next + beta * ( z_block_next @ (UV^T)^T )
    """
    def __init__(
        self,
        d_per_group: int,
        n_groups: int,
        n_experts: int = 4,
        gate_hidden: int = 128,
        dropout: float = 0.0,
        global_rank: int = 8,
        global_scale: float = 0.05,
    ):
        super().__init__()
        self.d = d_per_group
        self.G = n_groups
        self.Dtot = n_groups * d_per_group

        self.blocks = nn.ModuleList([
            MoEStableKoopman(d_per_group, n_experts=n_experts, gate_hidden=gate_hidden, dropout=dropout)
            for _ in range(n_groups)
        ])

        r = max(1, int(global_rank))
        self.global_rank = r
        self.Ug = nn.Parameter(torch.randn(self.Dtot, r) / math.sqrt(self.Dtot))
        self.Vg = nn.Parameter(torch.randn(self.Dtot, r) / math.sqrt(self.Dtot))

        self.raw_beta = nn.Parameter(torch.zeros(()))
        self.global_scale = float(global_scale)

    def beta(self) -> torch.Tensor:
        return self.global_scale * torch.tanh(self.raw_beta)

    def _global_coupling(self, z: torch.Tensor) -> torch.Tensor:
        return (z @ self.Vg) @ self.Ug.T

    def rollout(self, z0: torch.Tensor, steps: int, dt: float = 1.0) -> torch.Tensor:
        B, Dtot = z0.shape
        assert Dtot == self.Dtot, f"Expected z0 dim {self.Dtot}, got {Dtot}"

        z0g = z0.view(B, self.G, self.d)

        # gate weights per group: (B,G,M)
        w = torch.stack([self.blocks[g].gate_weights(z0g[:, g, :]) for g in range(self.G)], dim=1)

        # precompute KsT for all groups: (G,M,d,d)
        Ks = torch.stack([self.blocks[g].precompute_Ks(dt=dt, out_dtype=z0.dtype) for g in range(self.G)], dim=0)
        KsT = Ks.transpose(-1, -2)

        b = self.beta()

        z = z0
        zs = []
        for _ in range(steps):
            zg = z.view(B, self.G, self.d)  # (B,G,d)

            Z = torch.einsum("bgd,gmdk->bgmk", zg, KsT)          # (B,G,M,d)
            z_block_g = (w.unsqueeze(-1) * Z).sum(dim=2)         # (B,G,d)
            z_block = z_block_g.reshape(B, self.Dtot)

            z = z_block + b * self._global_coupling(z_block)
            zs.append(z)

        return torch.stack(zs, dim=1)

    def global_stability_reg_loss(self, rho0: float = 0.2, n_power_iters: int = 6) -> torch.Tensor:
        b = self.beta().detach()

        v = torch.randn(self.Dtot, device=self.Ug.device, dtype=self.Ug.dtype)
        v = v / (v.norm() + 1e-9)

        def apply(x):
            x = x.unsqueeze(0)
            y = x + b * ((x @ self.Vg) @ self.Ug.T)
            return y.squeeze(0)

        for _ in range(n_power_iters):
            v = apply(v)
            v = v / (v.norm() + 1e-9)

        norm_est = apply(v).norm()
        excess = torch.clamp(norm_est - rho0, min=0.0)
        return excess ** 2


# ======================================================================
# Forecaster output
# ======================================================================

@dataclass
class ForecastOutput:
    mu: torch.Tensor
    log_sigma: torch.Tensor
    z0: torch.Tensor
    z_roll: torch.Tensor
    x_recon: Optional[torch.Tensor] = None

    # added for stable training NLL
    mu_norm: Optional[torch.Tensor] = None
    log_sigma_norm: Optional[torch.Tensor] = None


# ======================================================================
# eSIKAE Forecaster (Option A)  -- exported as `eSIKAE`
# ======================================================================

class eSIKAE(nn.Module):
    """
    Forecasting model (Option A):
      - RevIN
      - Patchify + flow encoder (per patch per channel)
      - time_mix + var_mix
      - pool per-channel -> aggregate per-group -> concat z0_full
      - blockdiag(group MoE Koopman) + low-rank global coupling
      - per-channel head with optional channel embedding
    """
    def __init__(
        self,
        n_vars: int,
        context_len: int,
        horizon: int,
        patch_len: int = 16,
        d_model: Optional[int] = None,
        flow_hidden: int = 64,
        flow_layers: int = 3,
        flow_type: str = "RNVP",
        even_odd: bool = False,
        share_coup: bool = False,

        time_mixer_layers: int = 2,
        var_mixer_layers: int = 1,
        n_heads: int = 4,
        dropout: float = 0.0,

        # --- Option A knobs ---
        n_groups: Optional[int] = None,
        groups: Optional[List[List[int]]] = None,
        n_experts: int = 4,
        global_rank: int = 8,
        global_scale: float = 0.05,

        dt: float = 1.0,
        revin_affine: bool = True,
        recon_weight: float = 0.0,

        use_channel_emb: bool = True,

        device: str = "cpu",
    ):
        super().__init__()
        self.n_vars = int(n_vars)
        self.context_len = int(context_len)
        self.horizon = int(horizon)
        self.patch_len = int(patch_len)
        self.dt = float(dt)
        self.recon_weight = float(recon_weight)
        self.device = device
        self.use_channel_emb = bool(use_channel_emb)

        self.revin = RevIN(self.n_vars, affine=revin_affine).to(device)

        self.d_model = int(d_model) if d_model is not None else int(patch_len)

        self.use_lift = (self.d_model != self.patch_len)
        if self.use_lift:
            self.lift = nn.Linear(self.patch_len, self.d_model)
            self.unlift = nn.Linear(self.d_model, self.patch_len)
        else:
            self.lift = nn.Identity()
            self.unlift = nn.Identity()

        base_dist = MultivariateNormal(torch.zeros(self.d_model), torch.eye(self.d_model))
        Flow = stacked_NVP if flow_type.upper() == "RNVP" else stacked_NICE
        self.flow = Flow(
            d=self.d_model,
            k=max(1, self.d_model // 2),
            hidden=flow_hidden,
            n=flow_layers,
            base_dist=base_dist,
            even_odd=even_odd,
        ).to(device)

        if share_coup:
            attr = "coupling" if hasattr(self.flow, "coupling") else "bijectors"
            blocks = getattr(self.flow, attr)
            shared = blocks[0]
            setattr(self.flow, attr, nn.ModuleList([shared] * flow_layers))

        self.time_mix = nn.ModuleList([
            SelfAttnBlock(self.d_model, n_heads=n_heads, dropout=dropout)
            for _ in range(time_mixer_layers)
        ])
        self.var_mix = nn.ModuleList([
            SelfAttnBlock(self.d_model, n_heads=n_heads, dropout=dropout)
            for _ in range(var_mixer_layers)
        ])

        self.pool = AttentionPool(self.d_model)

        # groups
        if groups is not None:
            self.groups = [list(map(int, g)) for g in groups]
            self.n_groups = len(self.groups)
        else:
            if n_groups is None:
                n_groups = min(8, max(1, int(round(math.sqrt(self.n_vars)))))
            self.n_groups = int(n_groups)
            self.groups = default_groups(self.n_vars, self.n_groups)

        group_ids = torch.empty(self.n_vars, dtype=torch.long)
        for gid, idxs in enumerate(self.groups):
            for c in idxs:
                if c < 0 or c >= self.n_vars:
                    raise ValueError(f"Channel index {c} out of range [0,{self.n_vars-1}]")
                group_ids[c] = gid
        self.register_buffer("group_ids", group_ids, persistent=False)

        self.dynamics = BlockDiagMoEStableKoopmanLowRankGlobal(
            d_per_group=self.d_model,
            n_groups=self.n_groups,
            n_experts=n_experts,
            gate_hidden=max(64, 2 * self.d_model),
            dropout=dropout,
            global_rank=global_rank,
            global_scale=global_scale,
        ).to(device)

        if self.use_channel_emb:
            self.channel_emb = nn.Embedding(self.n_vars, self.d_model)
            nn.init.normal_(self.channel_emb.weight, std=0.02)
        else:
            self.channel_emb = None

        self.head = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, 2),
        )

    def _encode_tokens(self, x_ctx: torch.Tensor) -> Tuple[torch.Tensor, int]:
        patches, pad_len = patchify_nonoverlap(x_ctx, self.patch_len, pad=True)  # (B,C,N,P)
        B, C, N, P = patches.shape
        v = patches.reshape(B * C * N, P)
        v = self.lift(v)
        z, _ = self.flow(v)
        tokens = z.view(B, C * N, self.d_model)
        return tokens, pad_len

    def _decode_tokens_to_context(self, tokens: torch.Tensor, pad_len: int) -> torch.Tensor:
        B, TN, D = tokens.shape
        C = self.n_vars
        N = TN // C
        z = tokens.view(B * C * N, D)
        v = self.flow.inverse(z)
        v = self.unlift(v)
        patches = v.view(B, C, N, self.patch_len)
        return unpatchify_nonoverlap(patches, pad_len=pad_len)

    def _mix_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        B, TN, D = tokens.shape
        C = self.n_vars
        N = TN // C
        x = tokens.view(B, C, N, D)

        xt = x.view(B * C, N, D)
        for blk in self.time_mix:
            xt = blk(xt)
        x = xt.view(B, C, N, D)

        xv = x.permute(0, 2, 1, 3).contiguous().view(B * N, C, D)
        for blk in self.var_mix:
            xv = blk(xv)
        x = xv.view(B, N, C, D).permute(0, 2, 1, 3).contiguous()

        return x.view(B, C * N, D)

    def _pool_per_channel(self, tokens: torch.Tensor) -> torch.Tensor:
        B, TN, D = tokens.shape
        C = self.n_vars
        N = TN // C
        x = tokens.view(B, C, N, D)
        x_flat = x.reshape(B * C, N, D)
        z0_flat = self.pool(x_flat)
        return z0_flat.view(B, C, D)

    def _group_aggregate(self, z0_c: torch.Tensor) -> torch.Tensor:
        z0_g = []
        for idxs in self.groups:
            zg = z0_c[:, idxs, :].mean(dim=1, keepdim=True)
            z0_g.append(zg)
        return torch.cat(z0_g, dim=1)

    def forward(self, x_context: torch.Tensor, y_future: Optional[torch.Tensor] = None) -> ForecastOutput:
        assert x_context.ndim == 3 and x_context.shape[-1] == self.n_vars
        B, L, C = x_context.shape

        x_norm = self.revin(x_context, mode="norm")

        tokens, pad_len = self._encode_tokens(x_norm)
        tokens = self._mix_tokens(tokens)

        z0_c = self._pool_per_channel(tokens)
        z0_g = self._group_aggregate(z0_c)
        z0_full = z0_g.reshape(B, self.n_groups * self.d_model)

        z_roll_full = self.dynamics.rollout(z0_full, steps=self.horizon, dt=self.dt)
        z_roll_g = z_roll_full.view(B, self.horizon, self.n_groups, self.d_model)

        z_roll_var = z_roll_g[:, :, self.group_ids, :]

        if self.channel_emb is not None:
            ch = torch.arange(self.n_vars, device=z_roll_var.device)
            emb = self.channel_emb(ch).view(1, 1, self.n_vars, self.d_model)
            z_roll_var = z_roll_var + emb

        out = self.head(z_roll_var)              # (B,H,C,2)
        mu_norm = out[..., 0]                    # (B,H,C)  <-- normalized+affine space
        log_sigma_norm = out[..., 1].clamp(-10.0, 5.0)  # (B,H,C)

        # output in original scale (for evaluation)
        mu = self.revin(mu_norm, mode="denorm")

        if self.revin._last_std is None:
            raise RuntimeError("RevIN internal stats missing.")
        std = self.revin._last_std  # fp32 (B,1,C)

        # final log_sigma in original scale
        log_sigma = (
            log_sigma_norm.float()
            + torch.log(std.squeeze(1).clamp_min(1e-6)).unsqueeze(1)
        ).clamp(_LOGSIGMA_CLAMP[0], _LOGSIGMA_CLAMP[1]).to(mu.dtype)

        x_recon = None
        if self.recon_weight > 0.0:
            x_rec_norm = self._decode_tokens_to_context(tokens, pad_len=pad_len)
            x_recon = self.revin(x_rec_norm, mode="denorm")

        return ForecastOutput(
            mu=mu,
            log_sigma=log_sigma,
            z0=z0_full,
            z_roll=z_roll_full,
            x_recon=x_recon,
            mu_norm=mu_norm,
            log_sigma_norm=log_sigma_norm,
        )

    def loss(
        self,
        x_context: torch.Tensor,
        y_future: torch.Tensor,
        teacher_mu: Optional[torch.Tensor] = None,
        teacher_log_sigma: Optional[torch.Tensor] = None,
        distill_weight: float = 0.0,
        global_stab_weight: float = 0.0,
    ) -> Tuple[torch.Tensor, ForecastOutput]:

        fo = self.forward(x_context)

        # ------------------------------------------------------------------
        # IMPORTANT FIX:
        # Compute NLL in RevIN-normalized space (stable scale)
        # ------------------------------------------------------------------
        if fo.mu_norm is None or fo.log_sigma_norm is None:
            raise RuntimeError("mu_norm/log_sigma_norm missing from forward().")

        mean = self.revin._last_mean
        std = self.revin._last_std
        if mean is None or std is None:
            raise RuntimeError("RevIN stats missing inside loss().")

        std = std.clamp_min(_MIN_REVIN_STD)

        # y_norm = RevIN(y_future) using the SAME mean/std from context
        y_norm = (y_future.float() - mean) / std
        y_norm = y_norm.to(fo.mu_norm.dtype)
        if self.revin.affine:
            y_norm = y_norm * self.revin.gamma + self.revin.beta

        # NLL in normalized space (eps a bit larger to avoid tiny-sigma blowups)
        nll = gaussian_nll(y_norm, fo.mu_norm, fo.log_sigma_norm, eps=_MIN_REVIN_STD)
        total = nll

        if self.recon_weight > 0.0 and fo.x_recon is not None:
            total = total + self.recon_weight * F.l1_loss(fo.x_recon, x_context)

        if distill_weight > 0.0 and teacher_mu is not None and teacher_log_sigma is not None:
            total = total + distill_weight * gaussian_kl(
                teacher_mu, teacher_log_sigma, fo.mu, fo.log_sigma
            )

        if global_stab_weight > 0.0:
            total = total + global_stab_weight * self.dynamics.global_stability_reg_loss()

        return total, fo

    def configure_optimizers(self, lr: float = 1e-3, weight_decay: float = 1e-2):
        return torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)


# Backward/compat alias (if any code still imports this name)
eSIKAEForecaster = eSIKAE
