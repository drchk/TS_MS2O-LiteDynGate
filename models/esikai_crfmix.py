# esikai_crfmix.py -----------------------------------------------------------
# eSIKAE-CRFMix: Extended Slim Invertible Koopman Auto-Encoder + utilities
#
# ✅ Fixes included:
#  1) HorizonPrecision is a tridiagonal-CRF head and outputs:
#        {"diag_logits": [N,pred_len], "off_logits": [N,pred_len]} (optional off)
#     so training cannot accidentally receive [N,C] etc.
#
#  2) HorizonPrecisionPSD is the older PSD-conv head (kernel bw + diag d).
#     ✅ It accepts bw=... (for people who want that version).
#
#  3) ✅ Backward compatibility:
#        horizon_crf_loss is provided as an alias to horizon_psd_loss
#        (so your old "from models import horizon_crf_loss" works).
#
#  4) LowRankChannelMix (Woodbury invertible).
#  5) sample_horizon helper.
#
# Main model:
#   ✅ eSIKAE_CRF_Mix
# ---------------------------------------------------------------------------

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.multivariate_normal import MultivariateNormal


# ===================================================================== #
# Inline NICE                                                          #
# ===================================================================== #
class NICE(nn.Module):
    def __init__(self, d: int, k: int, hidden: int, base_dist, even_odd: bool = False):
        super().__init__()
        self.d, self.k = d, k
        self.net = nn.Sequential(
            nn.Linear(k, hidden),
            nn.LeakyReLU(),
            nn.Linear(hidden, d - k),
        )
        self.base_dist = base_dist
        self.even_odd = even_odd

    def _split(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.even_odd:
            return x[:, : x.shape[1] // 2], x[:, x.shape[1] // 2 :]
        return x[:, ::2], x[:, 1::2]

    def _merge(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        if not self.even_odd:
            return torch.cat([x1, x2], dim=-1)
        out = torch.zeros((x1.shape[0], x1.shape[1] + x2.shape[1]), device=x1.device, dtype=x1.dtype)
        out[:, ::2] = x1
        out[:, 1::2] = x2
        return out

    def forward(self, x: torch.Tensor, flip: bool = False):
        x1, x2 = self._split(x)
        if flip:
            x2, x1 = x1, x2

        z1, z2 = x1, x2 + self.net(x1)

        if flip:
            z2, z1 = z1, z2

        z_hat = self._merge(z1, z2)
        return z_hat, torch.zeros_like(z_hat[:, 0])  # logdet=0 (additive coupling)

    def inverse(self, z: torch.Tensor, flip: bool = False):
        z1, z2 = self._split(z)
        if flip:
            z2, z1 = z1, z2

        x1 = z1
        x2 = z2 - self.net(z1)

        if flip:
            x2, x1 = x1, x2

        return self._merge(x1, x2)


class stacked_NICE(nn.Module):
    def __init__(self, d: int, k: int, hidden: int, n: int, base_dist, even_odd: bool = False):
        super().__init__()
        self.bijectors = nn.ModuleList(
            [NICE(d, k + ((i % 2) * (d % 2)), hidden=hidden, base_dist=base_dist, even_odd=even_odd) for i in range(n)]
        )
        self.flips = [True if i % 2 else False for i in range(n)]
        self.base_dist = base_dist

    def forward(self, x: torch.Tensor):
        for bijector, f in zip(self.bijectors, self.flips):
            x, _ = bijector(x, flip=f)
        return x, torch.zeros_like(x[:, 0])

    def inverse(self, z: torch.Tensor):
        for bijector, f in zip(reversed(self.bijectors), reversed(self.flips)):
            z = bijector.inverse(z, flip=f)
        return z


# ===================================================================== #
# Inline RealNVP                                                       #
# ===================================================================== #
class R_NVP(nn.Module):
    def __init__(self, d: int, k: int, hidden: int, base_dist, even_odd: bool = False):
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

    def _split(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.even_odd:
            return x[:, : x.shape[1] // 2], x[:, x.shape[1] // 2 :]
        return x[:, ::2], x[:, 1::2]

    def _merge(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        if not self.even_odd:
            return torch.cat([x1, x2], dim=-1)
        out = torch.zeros((x1.shape[0], x1.shape[1] + x2.shape[1]), device=x1.device, dtype=x1.dtype)
        out[:, ::2] = x1
        out[:, 1::2] = x2
        return out

    def forward(self, x: torch.Tensor, flip: bool = False):
        x1, x2 = self._split(x)
        if flip:
            x2, x1 = x1, x2

        sig = self.sig_net(x1)
        mu = self.mu_net(x1)
        z1, z2 = x1, x2 * torch.exp(sig) + mu

        if flip:
            z2, z1 = z1, z2

        z_hat = self._merge(z1, z2)
        log_jacob = sig.sum(-1)
        return z_hat, log_jacob

    def inverse(self, z: torch.Tensor, flip: bool = False):
        z1, z2 = self._split(z)
        if flip:
            z2, z1 = z1, z2

        x1 = z1
        x2 = (z2 - self.mu_net(z1)) * torch.exp(-self.sig_net(z1))

        if flip:
            x2, x1 = x1, x2

        return self._merge(x1, x2)


class stacked_NVP(nn.Module):
    def __init__(self, d: int, k: int, hidden: int, n: int, base_dist, even_odd: bool = False):
        super().__init__()
        self.bijectors = nn.ModuleList(
            [R_NVP(d, k + ((i % 2) * (d % 2)), hidden=hidden, base_dist=base_dist, even_odd=even_odd) for i in range(n)]
        )
        self.flips = [True if i % 2 else False for i in range(n)]

    def forward(self, x: torch.Tensor):
        log_jacobs = []
        for bijector, f in zip(self.bijectors, self.flips):
            x, lj = bijector(x, flip=f)
            log_jacobs.append(lj)
        return x, sum(log_jacobs)

    def inverse(self, z: torch.Tensor):
        for bijector, f in zip(reversed(self.bijectors), reversed(self.flips)):
            z = bijector.inverse(z, flip=f)
        return z


# --------------------------------------------------------------------- #
# Low-rank Koopman operator K = U Vᵀ                                   #
# --------------------------------------------------------------------- #
class LowRankK(nn.Module):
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
        return (z @ self.V) @ self.U.T

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        K = self.mat(detach=False)
        K_inv = torch.linalg.pinv(K)
        return z @ K_inv.T


# --------------------------------------------------------------------- #
# Seasonal + low-rank Koopman: explicit 2D oscillators                  #
# --------------------------------------------------------------------- #
class SeasonalLowRankK(nn.Module):
    def __init__(self, d: int, r: int = 16, n_seasonal_pairs: int = 1, orthogonal_init: bool = False):
        super().__init__()
        assert 2 * n_seasonal_pairs <= d, "Not enough dims for requested seasonal pairs."
        self.d = d
        self.r = r
        self.n_seasonal_pairs = n_seasonal_pairs
        self.omega = nn.Parameter(torch.randn(n_seasonal_pairs))
        self.log_radial = nn.Parameter(torch.zeros(n_seasonal_pairs))

        remaining_dim = d - 2 * n_seasonal_pairs
        self.remaining_dim = remaining_dim
        self.lowrank = LowRankK(remaining_dim, r, orthogonal_init) if remaining_dim > 0 else None

    def mat(self, detach: bool = True) -> torch.Tensor:
        device = self.omega.device
        d = self.d
        p = self.n_seasonal_pairs
        K = torch.eye(d, device=device)

        cos = torch.cos(self.omega)
        sin = torch.sin(self.omega)
        radial = torch.exp(self.log_radial)

        for i in range(p):
            c, s, rho = cos[i], sin[i], radial[i]
            block = rho * torch.tensor([[c, -s], [s, c]], device=device)
            K[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = block

        if self.lowrank is not None:
            K[2 * p :, 2 * p :] = self.lowrank.mat(detach=False)

        return K.detach() if detach else K

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        B, _ = z.shape
        p = self.n_seasonal_pairs

        z_season = z[:, : 2 * p]
        z_rest = z[:, 2 * p :] if self.remaining_dim > 0 else None

        z_season = z_season.view(B, p, 2)
        cos = torch.cos(self.omega).view(1, p, 1)
        sin = torch.sin(self.omega).view(1, p, 1)
        radial = torch.exp(self.log_radial).view(1, p, 1)

        x = z_season[..., 0:1]
        y = z_season[..., 1:2]
        x_new = radial * (cos * x - sin * y)
        y_new = radial * (sin * x + cos * y)
        z_season_new = torch.cat([x_new, y_new], dim=-1).view(B, 2 * p)

        if self.remaining_dim > 0:
            z_rest_new = self.lowrank(z_rest)
            return torch.cat([z_season_new, z_rest_new], dim=-1)

        return z_season_new

    def seasonal_reg_loss(self) -> torch.Tensor:
        return (self.log_radial ** 2).mean()


# --------------------------------------------------------------------- #
# Adaptive residual gate α                                             #
# --------------------------------------------------------------------- #
class AlphaGate(nn.Module):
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
            a = torch.sigmoid(self.logit_alpha)
            return a.expand(z.shape[0], 1)
        a = torch.sigmoid(z @ self.w + self.b)
        return a.unsqueeze(-1)


class ResidualLowRankK(nn.Module):
    def __init__(self, d: int, r: int = 16, gate_mode: str = "scalar", orthogonal_init: bool = False):
        super().__init__()
        self.core = LowRankK(d, r, orthogonal_init)
        self.gate = AlphaGate(d, mode=gate_mode)
        self.d = d

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        a = self.gate(z)
        return (1 - a) * z + a * self.core(z)

    def stability_reg_loss(self, rho0: float = 1.0, n_power_iters: int = 5) -> torch.Tensor:
        if self.gate.mode != "scalar":
            return torch.tensor(0.0, device=self.core.U.device)

        a = torch.sigmoid(self.gate.logit_alpha)
        K = self.core.mat(detach=False)
        d = K.shape[0]
        I = torch.eye(d, device=K.device, dtype=K.dtype)
        M = (1.0 - a) * I + a * K

        v = torch.randn(d, device=M.device, dtype=M.dtype)
        v = v / (v.norm() + 1e-9)
        for _ in range(n_power_iters):
            v = M.T @ (M @ v)
            v = v / (v.norm() + 1e-9)

        r = (M @ v).norm()
        excess = torch.clamp(r - rho0, min=0.0)
        return excess ** 2


class ResidualSeasonalK(nn.Module):
    def __init__(self, d: int, r: int = 16, n_seasonal_pairs: int = 1, gate_mode: str = "scalar", orthogonal_init: bool = False):
        super().__init__()
        self.core = SeasonalLowRankK(d, r, n_seasonal_pairs, orthogonal_init)
        self.gate = AlphaGate(d, mode=gate_mode)
        self.d = d

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        a = self.gate(z)
        return (1 - a) * z + a * self.core(z)

    def seasonal_reg_loss(self) -> torch.Tensor:
        return self.core.seasonal_reg_loss()

    def stability_reg_loss(self, rho0: float = 1.0, n_power_iters: int = 5) -> torch.Tensor:
        if self.gate.mode != "scalar":
            return torch.tensor(0.0, device=self.core.omega.device)

        a = torch.sigmoid(self.gate.logit_alpha)
        K = self.core.mat(detach=False)
        d = K.shape[0]
        I = torch.eye(d, device=K.device, dtype=K.dtype)
        M = (1.0 - a) * I + a * K

        v = torch.randn(d, device=M.device, dtype=M.dtype)
        v = v / (v.norm() + 1e-9)
        for _ in range(n_power_iters):
            v = M.T @ (M @ v)
            v = v / (v.norm() + 1e-9)

        r = (M @ v).norm()
        excess = torch.clamp(r - rho0, min=0.0)
        return excess ** 2


# ===================================================================== #
# (2) Low-rank invertible channel mixer (Woodbury)                      #
# ===================================================================== #
class LowRankChannelMix(nn.Module):
    """
    Invertible channel mixing: M = I + A B^T, A,B in R^{C x r}.
    Applies per time-step: x_t <- x_t M
    """
    def __init__(self, n_channels: int, rank: int = 16, init_scale: float = 1e-2):
        super().__init__()
        self.C = n_channels
        self.r = rank
        self.A = nn.Parameter(init_scale * torch.randn(n_channels, rank))
        self.B = nn.Parameter(init_scale * torch.randn(n_channels, rank))

    def _gram(self, dtype=None, device=None) -> torch.Tensor:
        A = self.A
        B = self.B
        if dtype is not None:
            A = A.to(dtype)
            B = B.to(dtype)
        if device is not None:
            A = A.to(device)
            B = B.to(device)
        I = torch.eye(self.r, device=A.device, dtype=A.dtype)
        return I + (B.T @ A)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + (x @ self.A) @ self.B.T

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        G = self._gram(dtype=x.dtype, device=x.device)          # (r,r)
        XA = x @ self.A                                         # (..., r)
        Y = torch.linalg.solve(G.T, XA.reshape(-1, self.r).T).T  # (N,r)
        Y = Y.reshape(*XA.shape)
        return x - (Y @ self.B.T)


# ===================================================================== #
# (1) TRIDIAGONAL CRF precision head (this is what your loop uses)      #
# ===================================================================== #
class HorizonPrecision(nn.Module):
    """
    Tridiagonal-CRF head.
    Outputs dict:
      - diag_logits: [N, pred_len]
      - off_logits : [N, pred_len]  (optional if use_offdiag=False)
    """
    def __init__(
        self,
        cond_dim: int,
        pred_len: int,
        hidden: int = 128,
        n_layers: int = 2,
        use_offdiag: bool = True,
        init_offdiag: float = 0.0,
        use_time_bias: bool = True,
    ):
        super().__init__()
        pred_len = int(pred_len)
        if pred_len < 8:
            raise ValueError(f"pred_len looks wrong ({pred_len}). Did you pass n_features by mistake?")
        self.pred_len = pred_len
        self.use_offdiag = bool(use_offdiag)

        layers = []
        in_dim = cond_dim
        for _ in range(max(1, int(n_layers))):
            layers += [nn.Linear(in_dim, hidden), nn.ReLU()]
            in_dim = hidden

        out_dim = self.pred_len + (self.pred_len if self.use_offdiag else 0)
        layers += [nn.Linear(in_dim, out_dim)]
        self.net = nn.Sequential(*layers)

        self.use_time_bias = bool(use_time_bias)
        if self.use_time_bias:
            self.diag_bias = nn.Parameter(torch.zeros(self.pred_len))
            self.off_bias = nn.Parameter(torch.zeros(self.pred_len)) if self.use_offdiag else None
        else:
            self.diag_bias = None
            self.off_bias = None

        self._init_offdiag = float(init_offdiag)

    def forward(self, cond: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.net(cond)

        diag_logits = out[:, : self.pred_len]
        if self.use_time_bias:
            diag_logits = diag_logits + self.diag_bias.view(1, self.pred_len)

        if self.use_offdiag:
            off_logits = out[:, self.pred_len : self.pred_len + self.pred_len]
            if self._init_offdiag != 0.0:
                off_logits = off_logits + self._init_offdiag
            if self.use_time_bias and (self.off_bias is not None):
                off_logits = off_logits + self.off_bias.view(1, self.pred_len)
            return {"diag_logits": diag_logits, "off_logits": off_logits}

        return {"diag_logits": diag_logits}


def crf_tridiag_nll_from_logits(
    err: torch.Tensor,
    diag_logits: torch.Tensor,
    off_logits: Optional[torch.Tensor] = None,
    *,
    s_scale: float = 0.25,
    min_l: float = 1e-3,
    smooth_w: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Cholesky L (lower bidiagonal):
      L_{t,t}   = l_t > 0
      L_{t,t-1} = s_t, with s_0 = 0
    Precision P = L L^T
    NLL ~ 0.5( ||L^T e||^2 - logdet(P) )
    """
    if err.dim() != 2:
        raise ValueError(f"err must be [N,T], got {err.shape}")
    N, T = err.shape
    if diag_logits.shape != (N, T):
        raise ValueError(f"diag_logits must be {N,T}, got {diag_logits.shape}")

    l = F.softplus(diag_logits) + min_l

    if off_logits is None:
        s = torch.zeros_like(l)
    else:
        if off_logits.shape != (N, T):
            raise ValueError(f"off_logits must be {N,T}, got {off_logits.shape}")
        s = torch.tanh(off_logits) * s_scale
        s[:, 0] = 0.0

    # y = L^T e (upper bidiagonal)
    y = l * err
    y[:, :-1] = y[:, :-1] + s[:, 1:] * err[:, 1:]

    quad = (y * y).sum(dim=-1)
    logdet = 2.0 * torch.log(l).sum(dim=-1)
    nll = 0.5 * (quad - logdet)
    nll_mean = nll.mean()

    smooth = err.new_tensor(0.0)
    if smooth_w > 0:
        logl = torch.log(l)
        smooth_l = (logl[:, 1:] - logl[:, :-1]).pow(2).mean()
        smooth_s = (s[:, 1:] - s[:, :-1]).pow(2).mean()
        smooth = 0.5 * smooth_l + 0.5 * smooth_s
        nll_mean = nll_mean + smooth_w * smooth

    dbg = {
        "l_min": float(l.min().detach().cpu()),
        "l_mean": float(l.mean().detach().cpu()),
        "l_max": float(l.max().detach().cpu()),
        "s_abs_mean": float(s.abs().mean().detach().cpu()),
        "nll": float(nll_mean.detach().cpu()),
        "smooth": float(smooth.detach().cpu()),
    }
    return nll_mean, dbg


# ===================================================================== #
# PSD-conv precision head (THIS is the one that uses bw=...)            #
# ===================================================================== #
class HorizonPrecisionPSD(nn.Module):
    """
    Outputs kernel k (bw) and diagonal d (pred_len).
    This is NOT the tridiagonal CRF used by your current training loop.
    """
    def __init__(self, cond_dim: int, pred_len: int, bw: int = 7, hidden: int = 128):
        super().__init__()
        bw = int(bw)
        pred_len = int(pred_len)
        if bw < 3 or bw % 2 != 1:
            raise ValueError(f"bw must be odd >=3, got {bw}")
        if pred_len < 8:
            raise ValueError(f"pred_len looks wrong ({pred_len})")

        self.pred_len = pred_len
        self.bw = bw
        self.net = nn.Sequential(
            nn.Linear(cond_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, bw + pred_len),
        )

    def forward(self, cond: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.net(cond)
        k_raw = out[:, : self.bw]
        u_raw = out[:, self.bw : self.bw + self.pred_len]

        k = k_raw / (k_raw.norm(dim=-1, keepdim=True) + 1e-6)
        inc = F.softplus(u_raw) + 1e-6
        d = torch.cumsum(inc, dim=-1)
        d = d / (d.mean(dim=-1, keepdim=True) + 1e-6)
        return k, d


def horizon_psd_loss(residual: torch.Tensor, k: torch.Tensor, d: torch.Tensor, bw: int, conv_weight: float = 0.5) -> torch.Tensor:
    N, T = residual.shape
    pad = bw // 2
    x = residual.unsqueeze(1)
    x = F.pad(x, (pad, pad), mode="constant", value=0)
    x_unf = x.unfold(dimension=2, size=bw, step=1).squeeze(1)  # (N,T,bw)
    y = (x_unf * k.unsqueeze(1)).sum(dim=-1)                   # (N,T)
    return (d * (residual ** 2)).mean() + conv_weight * (y ** 2).mean()


# ✅ Backward compatible alias (your earlier __init__.py tried to import this)
horizon_crf_loss = horizon_psd_loss


def smoothness_penalty(d: torch.Tensor) -> torch.Tensor:
    if d.shape[1] < 3:
        return d.new_tensor(0.0)
    dd = d[:, 1:] - d[:, :-1]
    return (dd ** 2).mean()


# ===================================================================== #
# Multi-horizon helper                                                  #
# ===================================================================== #
@dataclass
class HorizonSample:
    pred_len: int
    mask: torch.Tensor  # (N, pred_len_max)


def sample_horizon(pred_len_max: int, choices: Sequence[int], device, N: int) -> HorizonSample:
    valid = [c for c in choices if c <= pred_len_max]
    if not valid:
        valid = [pred_len_max]
    idx = torch.randint(0, len(valid), (1,), device=device).item()
    H = int(valid[idx])
    mask = torch.zeros(N, pred_len_max, device=device)
    mask[:, :H] = 1.0
    return HorizonSample(pred_len=H, mask=mask)


# ===================================================================== #
# eSIKAE_CRF_Mix (main model)                                           #
# ===================================================================== #
class eSIKAE_CRF_Mix(nn.Module):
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
        n_seasonal_pairs: int = 0,
        use_latent_residual: bool = True,
        residual_hidden_dim: Optional[int] = None,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = input_dim
        self.device = device
        self.positive_nonlin = positive_nonlin
        self.bounded = bounded
        self.n_seasonal_pairs = n_seasonal_pairs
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

        if n_seasonal_pairs > 0:
            mode = residual if isinstance(residual, str) else ("scalar" if residual else None)
            if mode:
                self.K = ResidualSeasonalK(self.latent_dim, rank, n_seasonal_pairs, mode).to(device)
            else:
                self.K = SeasonalLowRankK(self.latent_dim, rank, n_seasonal_pairs).to(device)
        else:
            mode = residual if isinstance(residual, str) else ("scalar" if residual else None)
            if mode:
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

    def one_step_ahead(self, z: torch.Tensor) -> torch.Tensor:
        return self.K(z)

    def forward(self, x: torch.Tensor):
        z = self.encode(x)
        z_next = self.one_step_ahead(z)
        x_next = self.decode(z_next, use_residual=True)
        return x_next, z, z_next

    def alpha(self, z: torch.Tensor) -> torch.Tensor:
        if hasattr(self.K, "gate") and isinstance(self.K.gate, AlphaGate):
            return self.K.gate(z)
        return torch.zeros(z.shape[0], 1, device=z.device, dtype=z.dtype)

    def latent_residual_orthogonal_loss(self, z: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        if (not self.use_latent_residual) or (self.residual_head is None):
            return torch.tensor(0.0, device=z.device)

        r = self.residual_head(z)
        with torch.no_grad():
            kz = self.one_step_ahead(z)

        r_norm = r / (r.norm(dim=-1, keepdim=True) + eps)
        kz_norm = kz / (kz.norm(dim=-1, keepdim=True) + eps)
        cos_theta = (r_norm * kz_norm).sum(dim=-1)
        return (cos_theta ** 2).mean()

    def latent_rollout(
        self,
        z0: torch.Tensor,
        steps: int,
        teacher_latents: Optional[torch.Tensor] = None,
        teacher_forcing_prob: float = 0.0,
    ) -> torch.Tensor:
        z_curr = z0
        zs = []
        use_tf = (teacher_latents is not None) and (teacher_forcing_prob > 0.0) and self.training

        for t in range(steps):
            z_next_model = self.one_step_ahead(z_curr)
            if use_tf:
                z_teacher_t = teacher_latents[:, t, :]
                if teacher_forcing_prob >= 1.0:
                    z_next = z_teacher_t
                else:
                    mask = (torch.rand(z_next_model.shape[0], 1, device=z_next_model.device, dtype=z_next_model.dtype) < teacher_forcing_prob).float()
                    z_next = mask * z_teacher_t + (1.0 - mask) * z_next_model
            else:
                z_next = z_next_model

            zs.append(z_next)
            z_curr = z_next

        return torch.stack(zs, dim=1)

    def configure_optimizers(self, lr: float = 1e-3, K_lr: Optional[float] = None, weight_decay: float = 0.0):
        if K_lr is None:
            K_lr = lr
        params_core = [p for n, p in self.named_parameters() if not n.startswith("K.")]
        return torch.optim.Adam(
            [
                {"params": params_core, "lr": lr, "weight_decay": weight_decay},
                {"params": self.K.parameters(), "lr": K_lr, "weight_decay": weight_decay},
            ]
        )

    def seasonal_reg_loss(self) -> torch.Tensor:
        if hasattr(self.K, "seasonal_reg_loss"):
            return self.K.seasonal_reg_loss()
        if hasattr(self.K, "core") and hasattr(self.K.core, "seasonal_reg_loss"):
            return self.K.core.seasonal_reg_loss()
        return torch.tensor(0.0, device=self.device)

    def stability_reg_loss(self, rho0: float = 1.0, n_power_iters: int = 5) -> torch.Tensor:
        if hasattr(self.K, "stability_reg_loss"):
            return self.K.stability_reg_loss(rho0=rho0, n_power_iters=n_power_iters)
        if hasattr(self.K, "core") and hasattr(self.K.core, "stability_reg_loss"):
            return self.K.core.stability_reg_loss(rho0=rho0, n_power_iters=n_power_iters)
        return torch.tensor(0.0, device=self.device)


__all__ = [
    "eSIKAE_CRF_Mix",
    "LowRankChannelMix",
    "HorizonPrecision",
    "crf_tridiag_nll_from_logits",
    "HorizonPrecisionPSD",
    "horizon_psd_loss",
    "horizon_crf_loss",  # alias
    "smoothness_penalty",
    "sample_horizon",
    "HorizonSample",
]


if __name__ == "__main__":
    torch.manual_seed(0)

    model = eSIKAE_CRF_Mix(
        input_dim=96,
        hidden_dim=32,
        n_layers_encoder=2,
        rank=8,
        residual="state",
        n_seasonal_pairs=0,
        use_latent_residual=True,
        device="cpu",
    )

    mixer = LowRankChannelMix(n_channels=7, rank=8)
    x = torch.randn(4, 96, 7)
    xm = mixer(x)
    xr = mixer.inverse(xm)
    print("channel mix recon error:", (x - xr).abs().max().item())

    pred_len = 336
    hp = HorizonPrecision(cond_dim=model.latent_dim + 1, pred_len=pred_len, hidden=128, use_offdiag=True)
    resid = torch.randn(32, pred_len)
    z0 = torch.randn(32, model.latent_dim)
    cond = torch.cat([z0, model.alpha(z0)], dim=-1)
    out = hp(cond)
    nll, dbg = crf_tridiag_nll_from_logits(resid, out["diag_logits"], out.get("off_logits", None), smooth_w=1e-3)
    print("tridiag crf nll:", float(nll), "dbg:", dbg)

    hpsd = HorizonPrecisionPSD(cond_dim=model.latent_dim + 1, pred_len=pred_len, bw=7)
    k, d = hpsd(cond)
    loss_psd = horizon_psd_loss(resid, k, d, bw=7, conv_weight=0.5) + 1e-3 * smoothness_penalty(d)
    print("psd loss:", float(loss_psd))
