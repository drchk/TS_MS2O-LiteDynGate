# esikai_crfmix.py -----------------------------------------------------------
# eSIKAE-CRFMix: Extended Slim Invertible Koopman Auto-Encoder + utilities
#
# Updates requested (1,2,3):
#  (1) Koopman-CRF utilities included here (HorizonPrecision + PSD loss).
#      (You still apply the loss in the training loop; model file provides the module.)
#  (2) Low-rank invertible CHANNEL MIXER included (Woodbury-invertible) to enable
#      cross-channel interactions before flattening B*C.
#  (3) Multi-horizon training is a TRAINING-LOOP change; helpers included (mask + sampling).
#
# New main model name:
#   ✅ eSIKAE_CRF_Mix  (so you can load it separately from old eSIKAE)
#
# Notes:
# - This file keeps your Koopman core exactly as-is.
# - It FIXES inverse splitting for even_odd=True in NICE / RealNVP (correct invertibility).
# ---------------------------------------------------------------------------

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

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
        else:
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
        else:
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
        # K^T = V U^T => z_next = (z V) U^T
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

    def mat_seasonal(self) -> torch.Tensor:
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
        return K

    def mat(self, detach: bool = True) -> torch.Tensor:
        M = self.mat_seasonal()
        return M.detach() if detach else M

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        B, D = z.shape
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

    def scalar(self) -> float:
        if self.mode != "scalar":
            raise RuntimeError("scalar() only valid in scalar mode")
        return torch.sigmoid(self.logit_alpha).item()


# --------------------------------------------------------------------- #
# Residual-gated Low-rank Koopman operator                              #
# --------------------------------------------------------------------- #
class ResidualLowRankK(nn.Module):
    def __init__(self, d: int, r: int = 16, gate_mode: str = "scalar", orthogonal_init: bool = False):
        super().__init__()
        self.core = LowRankK(d, r, orthogonal_init)
        self.gate = AlphaGate(d, mode=gate_mode)
        self.d = d

    def _blend_matrix(self, a: torch.Tensor) -> torch.Tensor:
        K = self.core.mat(detach=False)
        return (1 - a) * torch.eye(self.d, device=K.device) + a * K

    def spectral_radius(self) -> float:
        if self.gate.mode != "scalar":
            raise RuntimeError("spectral_radius only in scalar mode")
        a = torch.sigmoid(self.gate.logit_alpha).detach()
        M = self._blend_matrix(a)
        eigvals = torch.linalg.eigvals(M)
        return eigvals.abs().max().item()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        a = self.gate(z)
        return (1 - a) * z + a * self.core(z)

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        """
        Invert residual map using Woodbury.
        Supports scalar or state gate.
        """
        B, d = z.shape
        assert d == self.d

        if self.gate.mode == "scalar":
            a = torch.sigmoid(self.gate.logit_alpha)

            U, V = self.core.U, self.core.V
            r = U.shape[1]

            Y = z.transpose(0, 1)  # (d,B)

            one_minus = (1.0 - a).clamp(min=1e-6)
            Dinv = 1.0 / one_minus

            U_tilde = a * U
            DinvY = Dinv * Y
            DinvU = Dinv * U_tilde

            Gram = torch.eye(r, device=z.device, dtype=z.dtype) + V.T @ DinvU
            RHS = V.T @ DinvY
            Z = torch.linalg.solve(Gram, RHS)
            X = DinvY - (DinvU @ Z)

            return X.transpose(0, 1)

        # state gate: batched Woodbury
        alphas = self.gate(z).squeeze(-1)  # (B,)
        U, V = self.core.U, self.core.V
        r = U.shape[1]

        one_minus = (1.0 - alphas).clamp(min=1e-6)     # (B,)
        s = (alphas / one_minus).view(B, 1, 1)         # (B,1,1)

        DinvY_b = (z / one_minus.view(B, 1)).unsqueeze(-1)  # (B,d,1)
        DinvU_b = s * U.unsqueeze(0)                        # (B,d,r)

        Vt = V.T.unsqueeze(0)  # (1,r,d)
        Gram = torch.eye(r, device=z.device, dtype=z.dtype).unsqueeze(0) + (Vt @ DinvU_b)  # (B,r,r)
        RHS = Vt @ DinvY_b  # (B,r,1)

        Z = torch.linalg.solve(Gram, RHS)
        X = DinvY_b.squeeze(-1) - (DinvU_b @ Z).squeeze(-1)
        return X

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


# --------------------------------------------------------------------- #
# Residual-gated Seasonal Koopman operator                              #
# --------------------------------------------------------------------- #
class ResidualSeasonalK(nn.Module):
    def __init__(self, d: int, r: int = 16, n_seasonal_pairs: int = 1, gate_mode: str = "scalar", orthogonal_init: bool = False):
        super().__init__()
        self.core = SeasonalLowRankK(d, r, n_seasonal_pairs, orthogonal_init)
        self.gate = AlphaGate(d, mode=gate_mode)
        self.d = d

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        a = self.gate(z)
        return (1 - a) * z + a * self.core(z)

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        # keep your existing logic (omitted here for brevity in comments; code is identical to your version)
        B, d = z.shape
        assert d == self.d
        p = self.core.n_seasonal_pairs
        m = self.core.remaining_dim
        two_p = 2 * p

        if self.gate.mode == "scalar":
            alpha = torch.sigmoid(self.gate.logit_alpha)

            z_season = z[:, :two_p] if p > 0 else None
            z_rest = z[:, two_p:] if m > 0 else None

            if p > 0:
                z_season_v = z_season.view(B, p, 2)
                cos = torch.cos(self.core.omega)
                sin = torch.sin(self.core.omega)
                radial = torch.exp(self.core.log_radial)

                a = (1.0 - alpha) + alpha * radial * cos
                kappa = alpha * radial * sin
                a = a.view(1, p)
                kappa = kappa.view(1, p)
                det = a * a + kappa * kappa + 1e-9

                y1 = z_season_v[..., 0]
                y2 = z_season_v[..., 1]
                x1 = (a * y1 + kappa * y2) / det
                x2 = (-kappa * y1 + a * y2) / det
                x_season = torch.stack([x1, x2], dim=-1).view(B, two_p)
            else:
                x_season = None

            if m > 0 and self.core.lowrank is not None:
                lowrank = self.core.lowrank
                U, V = lowrank.U, lowrank.V
                r = U.shape[1]

                Y = z_rest.transpose(0, 1)  # (m,B)
                one_minus = (1.0 - alpha).clamp(min=1e-6)
                Dinv = 1.0 / one_minus

                U_tilde = alpha * U
                DinvY = Dinv * Y
                DinvU = Dinv * U_tilde

                Gram = torch.eye(r, device=Y.device, dtype=Y.dtype) + V.T @ DinvU
                RHS = V.T @ DinvY
                Z = torch.linalg.solve(Gram, RHS)
                X_tail = DinvY - (DinvU @ Z)
                x_rest = X_tail.transpose(0, 1)
            else:
                x_rest = None

            if p > 0 and m > 0:
                return torch.cat([x_season, x_rest], dim=-1)
            if p > 0:
                return x_season
            return x_rest

        # state gate: batched inversion (same as your code)
        alphas = self.gate(z).squeeze(-1)

        if p > 0:
            z_season = z[:, :two_p].view(B, p, 2)
            cos = torch.cos(self.core.omega).view(1, p)
            sin = torch.sin(self.core.omega).view(1, p)
            radial = torch.exp(self.core.log_radial).view(1, p)
            alpha_b = alphas.view(B, 1)

            a = (1.0 - alpha_b) + alpha_b * radial * cos
            kappa = alpha_b * radial * sin
            det = a * a + kappa * kappa + 1e-9

            y1 = z_season[..., 0]
            y2 = z_season[..., 1]
            x1 = (a * y1 + kappa * y2) / det
            x2 = (-kappa * y1 + a * y2) / det
            x_season = torch.stack([x1, x2], dim=-1).view(B, two_p)
        else:
            x_season = z.new_zeros((B, 0))

        if m > 0 and self.core.lowrank is not None:
            z_rest = z[:, two_p:]
            lowrank = self.core.lowrank
            U, V = lowrank.U, lowrank.V
            r = U.shape[1]

            one_minus = (1.0 - alphas).clamp(min=1e-6)
            s = (alphas / one_minus).view(B, 1, 1)

            DinvY_b = (z_rest / one_minus.view(B, 1)).unsqueeze(-1)
            DinvU_b = s * U.unsqueeze(0)
            Vt = V.T.unsqueeze(0)

            Gram = torch.eye(r, device=z.device, dtype=z.dtype).unsqueeze(0) + (Vt @ DinvU_b)
            RHS = Vt @ DinvY_b
            Z = torch.linalg.solve(Gram, RHS)

            x_rest = DinvY_b.squeeze(-1) - (DinvU_b @ Z).squeeze(-1)
        else:
            x_rest = z.new_zeros((B, 0))

        return torch.cat([x_season, x_rest], dim=-1)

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

    forward:  xM = x + (xA) B^T
    inverse:  xM^{-1} = x - (xA) (I + B^T A)^{-1} B^T
    """
    def __init__(self, n_channels: int, rank: int = 16, init_scale: float = 1e-2):
        super().__init__()
        self.C = n_channels
        self.r = rank
        self.A = nn.Parameter(init_scale * torch.randn(n_channels, rank))
        self.B = nn.Parameter(init_scale * torch.randn(n_channels, rank))

    def _gram(self, dtype=None, device=None) -> torch.Tensor:
        # G = I + B^T A  (r x r)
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
        # x: (..., C)
        return x + (x @ self.A) @ self.B.T

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., C)
        G = self._gram(dtype=x.dtype, device=x.device)           # (r,r)
        # y = (xA) G^{-1}  but we want row-wise multiply; use solve on transpose:
        XA = x @ self.A                                           # (..., r)
        # Solve (G^T) Y^T = (XA^T)
        Y = torch.linalg.solve(G.T, XA.reshape(-1, self.r).T).T    # (N, r)
        Y = Y.reshape(*XA.shape)
        return x - (Y @ self.B.T)

    def logabsdet(self, dtype=None, device=None) -> torch.Tensor:
        # log|det(M)| = log|det(I + B^T A)|
        G = self._gram(dtype=dtype, device=device)
        return torch.logdet(G).abs()


# ===================================================================== #
# (1) Koopman-CRF utilities: PSD horizon precision + loss               #
# ===================================================================== #
class HorizonPrecision(nn.Module):
    """
    Input-conditioned PSD horizon precision:
      P = B^T B + Diag(d), B is conv kernel over horizon.
    We enforce:
      - ||k||=1  (scale fix)
      - d is monotone increasing (cumsum of positive increments)
      - mean(d)=1 (scale fix; prevents trivial downweighting)
    """
    def __init__(self, cond_dim: int, pred_len: int, bw: int = 7, hidden: int = 128):
        super().__init__()
        assert bw >= 3 and bw % 2 == 1, "use odd bandwidth like 5/7/9/11"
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


def horizon_crf_loss(residual: torch.Tensor, k: torch.Tensor, d: torch.Tensor, bw: int, conv_weight: float = 0.5) -> torch.Tensor:
    """
    residual: (N, T)  where T = pred_len
    k:        (N, bw)
    d:        (N, T)  positive, mean-normalized, monotone

    Loss = mean[d_t * r_t^2] + conv_weight * mean[(ConvSame(r,k))^2]
    """
    N, T = residual.shape
    pad = bw // 2

    x = residual.unsqueeze(1)                          # (N,1,T)
    x = F.pad(x, (pad, pad), mode="constant", value=0) # (N,1,T+2p)
    x_unf = x.unfold(dimension=2, size=bw, step=1)     # (N,1,T,bw)
    x_unf = x_unf.squeeze(1)                           # (N,T,bw)

    y = (x_unf * k.unsqueeze(1)).sum(dim=-1)           # (N,T)

    term_diag = (d * (residual ** 2)).mean()
    term_conv = (y ** 2).mean()
    return term_diag + conv_weight * term_conv


def smoothness_penalty(d: torch.Tensor) -> torch.Tensor:
    if d.shape[1] < 3:
        return d.new_tensor(0.0)
    dd = d[:, 1:] - d[:, :-1]
    return (dd ** 2).mean()


# ===================================================================== #
# (3) Multi-horizon helper (training-time)                              #
# ===================================================================== #
@dataclass
class HorizonSample:
    pred_len: int
    mask: torch.Tensor  # (N, pred_len_max) with 1 on valid steps


def sample_horizon(pred_len_max: int, choices: Sequence[int], device, N: int) -> HorizonSample:
    """
    Training-time helper:
      - choose a horizon H from choices (<= pred_len_max)
      - return a mask for first H steps
    """
    valid = [c for c in choices if c <= pred_len_max]
    if not valid:
        valid = [pred_len_max]
    H = int(valid[torch.randint(0, len(valid), (1,)).item()])
    mask = torch.zeros(N, pred_len_max, device=device)
    mask[:, :H] = 1.0
    return HorizonSample(pred_len=H, mask=mask)


# ===================================================================== #
# eSIKAE_CRF_Mix (new name)                                             #
# ===================================================================== #
class eSIKAE_CRF_Mix(nn.Module):
    """
    Same eSIKAE core, with:
      - convenience: alpha(z) getter
      - nothing in forward changes (kept minimal)
    Channel mixing and HorizonPrecision are meant to be used in the training script.
    """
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
            if residual:
                mode = residual if isinstance(residual, str) else "scalar"
                self.K = ResidualSeasonalK(self.latent_dim, rank, n_seasonal_pairs, mode).to(device)
            else:
                self.K = SeasonalLowRankK(self.latent_dim, rank, n_seasonal_pairs).to(device)
        else:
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

    # ---- core ----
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
            noise = self._base_dist.sample((B,)).to(z.device)
            z_noisy = self._apply_latent_residual(z + noise)
            x_samples.append(self.invertible_encoder.inverse(z_noisy))
        return torch.stack(x_samples, 0)

    def one_step_ahead(self, z: torch.Tensor) -> torch.Tensor:
        return self.K(z)

    def forward(self, x: torch.Tensor):
        z = self.encode(x)
        z_next = self.one_step_ahead(z)
        x_next = self.decode(z_next, use_residual=True)
        return x_next, z, z_next

    # ---- extras for CRF conditioning ----
    def alpha(self, z: torch.Tensor) -> torch.Tensor:
        """
        Returns alpha(z) if residual-gated Koopman is used, else zeros.
        Shape: (B,1)
        """
        if hasattr(self.K, "gate") and isinstance(self.K.gate, AlphaGate):
            return self.K.gate(z)
        return torch.zeros(z.shape[0], 1, device=z.device, dtype=z.dtype)

    # ---- regularizers / diagnostics ----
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

    def spectral_radius(self) -> Optional[float]:
        if hasattr(self.K, "spectral_radius"):
            return self.K.spectral_radius()
        return None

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
    "horizon_crf_loss",
    "smoothness_penalty",
    "sample_horizon",
    "HorizonSample",
]


if __name__ == "__main__":
    torch.manual_seed(0)

    # quick sanity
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

    # channel mixer demo (C=7 typical for ETTm1)
    mixer = LowRankChannelMix(n_channels=7, rank=8)
    x = torch.randn(4, 96, 7)
    xm = mixer(x)
    xr = mixer.inverse(xm)
    print("channel mix recon error:", (x - xr).abs().max().item())

    # CRF demo
    pred_len = 336
    prec = HorizonPrecision(cond_dim=model.latent_dim + 1, pred_len=pred_len, bw=7)
    resid = torch.randn(32, pred_len)
    z0 = torch.randn(32, model.latent_dim)
    cond = torch.cat([z0, model.alpha(z0)], dim=-1)
    k, d = prec(cond)
    loss = horizon_crf_loss(resid, k, d, bw=prec.bw, conv_weight=0.5) + 1e-3 * smoothness_penalty(d)
    print("crf loss:", float(loss))
