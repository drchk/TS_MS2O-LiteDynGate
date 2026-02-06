# esikai.py --------------------------------------------------------------
# Extended Slim Invertible Koopman Auto-Encoder (eSIKAE)
# ----------------------------------------------------------------------
# Updates (speed, no logic change):
#   ✅ LowRankK.forward uses low-rank multiply: (z @ V) @ U.T (no d×d K)
#   ✅ ResidualLowRankK.inverse state-gate path is fully batched (no Python loops)
#   ✅ ResidualSeasonalK.inverse state-gate path is fully batched (no Python loops)
#   ✅ sample_decode uses correct MultivariateNormal.sample((B,)) shape
#
# Also:
#   ✅ NICE and RealNVP (stacked_NICE / stacked_NVP) are included inline
#      so you don't need to import from AIKAE.models.*
# ----------------------------------------------------------------------

from __future__ import annotations

import math
import torch
import torch.nn as nn
from torch.distributions.multivariate_normal import MultivariateNormal


# ===================================================================== #
# Inline NICE                                                          #
# ===================================================================== #
class NICE(nn.Module):
    def __init__(self, d, k, hidden, base_dist, even_odd: bool = False):
        super().__init__()
        self.d, self.k = d, k
        self.net = nn.Sequential(
            nn.Linear(k, hidden),
            nn.LeakyReLU(),
            nn.Linear(hidden, d - k),
        )
        self.base_dist = base_dist
        self.even_odd = even_odd

    def forward(self, x, flip: bool = False):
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
        return z_hat, 1  # logdet = 0 for additive coupling

    def inverse(self, z, flip: bool = False):
        # NOTE: for even_odd=True we still split by half here, matching your provided code
        z1, z2 = z[:, : z.shape[1] // 2], z[:, z.shape[1] // 2 :]

        if flip:
            z2, z1 = z1, z2

        x1 = z1
        x2 = z2 - self.net(z1)

        if flip:
            x2, x1 = x1, x2

        if not self.even_odd:
            return torch.cat([x1, x2], -1)
        else:
            out = torch.zeros_like(torch.cat([x1, x2], -1))
            out[:, ::2] = x1
            out[:, 1::2] = x2
            return out


class stacked_NICE(nn.Module):
    def __init__(self, d, k, hidden, n, base_dist, even_odd: bool = False):
        super().__init__()
        self.bijectors = nn.ModuleList(
            [NICE(d, k + ((i % 2) * (d % 2)), hidden=hidden, base_dist=base_dist, even_odd=even_odd) for i in range(n)]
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


# ===================================================================== #
# Inline RealNVP                                                       #
# ===================================================================== #
class R_NVP(nn.Module):
    def __init__(self, d, k, hidden, base_dist, even_odd: bool = False):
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

    def forward(self, x, flip: bool = False):
        if not self.even_odd:
            x1, x2 = x[:, : x.shape[1] // 2], x[:, x.shape[1] // 2 :]
        else:
            x1, x2 = x[:, ::2], x[:, 1::2]

        if flip:
            x2, x1 = x1, x2

        sig = self.sig_net(x1)
        mu = self.mu_net(x1)
        z1, z2 = x1, x2 * torch.exp(sig) + mu

        if flip:
            z2, z1 = z1, z2

        z_hat = torch.cat([z1, z2], dim=-1)
        log_jacob = sig.sum(-1)
        return z_hat, log_jacob

    def inverse(self, Z, flip: bool = False):
        # NOTE: for even_odd=True we still split by half here, matching your provided code
        z1, z2 = Z[:, : Z.shape[1] // 2], Z[:, Z.shape[1] // 2 :]

        if flip:
            z2, z1 = z1, z2

        x1 = z1
        x2 = (z2 - self.mu_net(z1)) * torch.exp(-self.sig_net(z1))

        if flip:
            x2, x1 = x1, x2

        if not self.even_odd:
            return torch.cat([x1, x2], -1)
        else:
            out = torch.zeros_like(torch.cat([x1, x2], -1))
            out[:, ::2] = x1
            out[:, 1::2] = x2
            return out


class stacked_NVP(nn.Module):
    def __init__(self, d, k, hidden, n, base_dist, even_odd: bool = False):
        super().__init__()
        self.bijectors = nn.ModuleList(
            [R_NVP(d, k + ((i % 2) * (d % 2)), hidden=hidden, base_dist=base_dist, even_odd=even_odd) for i in range(n)]
        )
        self.flips = [True if i % 2 else False for i in range(n)]

    def forward(self, x):
        log_jacobs = []
        for bijector, f in zip(self.bijectors, self.flips):
            x, lj = bijector(x, flip=f)  # ✅ fixed bug from provided snippet
            log_jacobs.append(lj)
        return x, sum(log_jacobs)

    def inverse(self, z):
        for bijector, f in zip(reversed(self.bijectors), reversed(self.flips)):
            z = bijector.inverse(z, flip=f)  # ✅ fixed bug from provided snippet
        return z


# --------------------------------------------------------------------- #
# Low-rank Koopman operator K = U Vᵀ                                   #
# --------------------------------------------------------------------- #
class LowRankK(nn.Module):
    """Low-rank Koopman operator with rank *r* ≪ *d*."""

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
        """Return the full K = U Vᵀ matrix (diagnostics only)."""
        M = self.U @ self.V.T
        return M.detach() if detach else M

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z_next = z K^T, K=U V^T => K^T = V U^T => z_next = (z V) U^T
        return (z @ self.V) @ self.U.T

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        K = self.mat(detach=False)
        K_inv = torch.linalg.pinv(K)
        return z @ K_inv.T


# --------------------------------------------------------------------- #
# Seasonal + low-rank Koopman: explicit 2D oscillators                  #
# --------------------------------------------------------------------- #
class SeasonalLowRankK(nn.Module):
    def __init__(
        self,
        d: int,
        r: int = 16,
        n_seasonal_pairs: int = 1,
        orthogonal_init: bool = False,
    ):
        super().__init__()
        assert 2 * n_seasonal_pairs <= d, "Not enough dims for requested seasonal pairs."
        self.d = d
        self.r = r
        self.n_seasonal_pairs = n_seasonal_pairs

        self.omega = nn.Parameter(torch.randn(n_seasonal_pairs))
        self.log_radial = nn.Parameter(torch.zeros(n_seasonal_pairs))

        remaining_dim = d - 2 * n_seasonal_pairs
        self.remaining_dim = remaining_dim
        if remaining_dim > 0:
            self.lowrank = LowRankK(remaining_dim, r, orthogonal_init)
        else:
            self.lowrank = None

    def mat_seasonal(self) -> torch.Tensor:
        device = self.omega.device
        d = self.d
        p = self.n_seasonal_pairs

        K = torch.eye(d, device=device)

        cos = torch.cos(self.omega)
        sin = torch.sin(self.omega)
        radial = torch.exp(self.log_radial)

        for i in range(p):
            c = cos[i]
            s = sin[i]
            ρ = radial[i]
            block = ρ * torch.tensor([[c, -s], [s, c]], device=device)
            K[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = block

        if self.lowrank is not None:
            K_rem = self.lowrank.mat(detach=False)
            K[2 * p :, 2 * p :] = K_rem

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
        else:
            return z_season_new

    def seasonal_reg_loss(self) -> torch.Tensor:
        return (self.log_radial ** 2).mean()

    def seasonal_eigenvalues(self) -> torch.Tensor:
        ρ = torch.exp(self.log_radial)
        ω = self.omega
        eigs_pos = ρ * torch.exp(1j * ω)
        eigs_neg = ρ * torch.exp(-1j * ω)
        return torch.stack([eigs_pos, eigs_neg], dim=-1).reshape(-1)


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
            α = torch.sigmoid(self.logit_alpha)
            return α.expand(z.shape[0], 1)
        else:
            α = torch.sigmoid(z @ self.w + self.b)
            return α.unsqueeze(-1)

    def scalar(self) -> float:
        if self.mode != "scalar":
            raise RuntimeError("scalar() only valid in scalar mode")
        return torch.sigmoid(self.logit_alpha).item()


# --------------------------------------------------------------------- #
# Residual-gated Low-rank Koopman operator                              #
# --------------------------------------------------------------------- #
class ResidualLowRankK(nn.Module):
    def __init__(
        self,
        d: int,
        r: int = 16,
        gate_mode: str = "scalar",
        orthogonal_init: bool = False,
    ):
        super().__init__()
        self.core = LowRankK(d, r, orthogonal_init)
        self.gate = AlphaGate(d, mode=gate_mode)
        self.d = d

    def _blend_matrix(self, α: torch.Tensor) -> torch.Tensor:
        K = self.core.mat(detach=False)
        return (1 - α) * torch.eye(self.d, device=K.device) + α * K

    def spectral_radius(self) -> float:
        if self.gate.mode != "scalar":
            raise RuntimeError("spectral_radius only in scalar mode")
        α = torch.sigmoid(self.gate.logit_alpha).detach()
        M = self._blend_matrix(α)
        eigvals = torch.linalg.eigvals(M)
        return eigvals.abs().max().item()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        α = self.gate(z)
        return (1 - α) * z + α * self.core(z)

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        """
        Invert residual map using Woodbury.
        """
        B, d = z.shape
        assert d == self.d

        if self.gate.mode == "scalar":
            alpha = torch.sigmoid(self.gate.logit_alpha)

            U = self.core.U
            V = self.core.V
            _, r = U.shape

            Y = z.transpose(0, 1)  # (d,B)

            one_minus_alpha = (1.0 - alpha).clamp(min=1e-6)
            Dinv = 1.0 / one_minus_alpha

            U_tilde = alpha * U

            DinvY = Dinv * Y
            DinvU = Dinv * U_tilde

            Gram = torch.eye(r, device=z.device, dtype=z.dtype) + V.T @ DinvU
            RHS = V.T @ DinvY

            Z = torch.linalg.solve(Gram, RHS)
            term = DinvU @ Z
            X = DinvY - term

            return X.transpose(0, 1)

        # ✅ state gate: batched Woodbury (no python loop)
        alphas = self.gate(z).squeeze(-1)  # (B,)
        U = self.core.U                   # (d,r)
        V = self.core.V                   # (d,r)
        r = U.shape[1]

        one_minus = (1.0 - alphas).clamp(min=1e-6)     # (B,)
        s = (alphas / one_minus).view(B, 1, 1)         # (B,1,1)

        DinvY_b = (z / one_minus.view(B, 1)).unsqueeze(-1)  # (B,d,1)
        DinvU_b = s * U.unsqueeze(0)                        # (B,d,r)

        Vt = V.T.unsqueeze(0)  # (1,r,d)

        Gram = torch.eye(r, device=z.device, dtype=z.dtype).unsqueeze(0) + (Vt @ DinvU_b)  # (B,r,r)
        RHS = Vt @ DinvY_b  # (B,r,1)

        Z = torch.linalg.solve(Gram, RHS)            # (B,r,1)
        term = (DinvU_b @ Z).squeeze(-1)             # (B,d)
        X = (DinvY_b.squeeze(-1) - term)             # (B,d)

        return X

    @torch.no_grad()
    def closed_form_alpha(self, z: torch.Tensor, z_target: torch.Tensor) -> float:
        if self.gate.mode != "scalar":
            raise RuntimeError("closed_form_alpha only in scalar mode")
        Kz = self.core(z)
        num = ((z - Kz) * (z - z_target)).sum()
        denom = ((z - Kz) ** 2).sum() + 1e-9
        return (num / denom).clamp(0.0, 1.0).item()

    def update_alpha(self, α_star: float, lr: float = 1e-2):
        if self.gate.mode != "scalar":
            return
        α_current = torch.sigmoid(self.gate.logit_alpha).item()
        α_new = (1 - lr) * α_current + lr * α_star
        self.gate.logit_alpha.data.copy_(torch.logit(torch.tensor(α_new)))

    def stability_reg_loss(self, rho0: float = 1.0, n_power_iters: int = 5) -> torch.Tensor:
        if self.gate.mode != "scalar":
            device = self.core.U.device
            return torch.tensor(0.0, device=device)

        α = torch.sigmoid(self.gate.logit_alpha)
        K = self.core.mat(detach=False)
        d = K.shape[0]
        I = torch.eye(d, device=K.device, dtype=K.dtype)
        M = (1.0 - α) * I + α * K

        v = torch.randn(d, device=M.device, dtype=M.dtype)
        v = v / (v.norm() + 1e-9)
        for _ in range(n_power_iters):
            v = M.T @ (M @ v)
            v = v / (v.norm() + 1e-9)

        Mv = M @ v
        r = Mv.norm()
        excess = torch.clamp(r - rho0, min=0.0)
        return excess ** 2


# --------------------------------------------------------------------- #
# Residual-gated Seasonal Koopman operator                              #
# --------------------------------------------------------------------- #
class ResidualSeasonalK(nn.Module):
    def __init__(
        self,
        d: int,
        r: int = 16,
        n_seasonal_pairs: int = 1,
        gate_mode: str = "scalar",
        orthogonal_init: bool = False,
    ):
        super().__init__()
        self.core = SeasonalLowRankK(d, r, n_seasonal_pairs, orthogonal_init)
        self.gate = AlphaGate(d, mode=gate_mode)
        self.d = d

    def _blend_matrix(self, α: torch.Tensor) -> torch.Tensor:
        K = self.core.mat(detach=False)
        return (1 - α) * torch.eye(self.d, device=K.device) + α * K

    def spectral_radius(self) -> float:
        if self.gate.mode != "scalar":
            raise RuntimeError("spectral_radius only in scalar mode")
        α = torch.sigmoid(self.gate.logit_alpha).detach()
        M = self._blend_matrix(α)
        eigvals = torch.linalg.eigvals(M)
        return eigvals.abs().max().item()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        α = self.gate(z)
        return (1 - α) * z + α * self.core(z)

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        """
        Invert residual seasonal map using block structure.
        Batched for state gate (no Python loops).
        """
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
                # same as earlier scalar helper logic, inlined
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
                U = lowrank.U
                V = lowrank.V
                _, r = U.shape

                Y = z_rest.transpose(0, 1)  # (m,B)
                one_minus_alpha = (1.0 - alpha).clamp(min=1e-6)
                Dinv = 1.0 / one_minus_alpha

                U_tilde = alpha * U
                DinvY = Dinv * Y
                DinvU = Dinv * U_tilde

                Gram = torch.eye(r, device=Y.device, dtype=Y.dtype) + V.T @ DinvU
                RHS = V.T @ DinvY

                Z = torch.linalg.solve(Gram, RHS)
                term = DinvU @ Z
                X_tail = DinvY - term
                x_rest = X_tail.transpose(0, 1)  # (B,m)
            else:
                x_rest = None

            if p > 0 and m > 0:
                return torch.cat([x_season, x_rest], dim=-1)
            elif p > 0:
                return x_season
            else:
                return x_rest

        # ✅ state gate: fully batched inversion (seasonal 2×2 + tail Woodbury)
        alphas = self.gate(z).squeeze(-1)  # (B,)

        # seasonal block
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

        # tail block (batched Woodbury)
        if m > 0 and self.core.lowrank is not None:
            z_rest = z[:, two_p:]  # (B,m)
            lowrank = self.core.lowrank
            U = lowrank.U  # (m,r)
            V = lowrank.V  # (m,r)
            r = U.shape[1]

            one_minus = (1.0 - alphas).clamp(min=1e-6)
            s = (alphas / one_minus).view(B, 1, 1)

            DinvY_b = (z_rest / one_minus.view(B, 1)).unsqueeze(-1)  # (B,m,1)
            DinvU_b = s * U.unsqueeze(0)                              # (B,m,r)

            Vt = V.T.unsqueeze(0)  # (1,r,m)

            Gram = torch.eye(r, device=z.device, dtype=z.dtype).unsqueeze(0) + (Vt @ DinvU_b)
            RHS = Vt @ DinvY_b

            Z = torch.linalg.solve(Gram, RHS)                # (B,r,1)
            term = (DinvU_b @ Z).squeeze(-1)                 # (B,m)
            x_rest = (DinvY_b.squeeze(-1) - term)            # (B,m)
        else:
            x_rest = z.new_zeros((B, 0))

        return torch.cat([x_season, x_rest], dim=-1)

    def seasonal_reg_loss(self) -> torch.Tensor:
        return self.core.seasonal_reg_loss()

    def stability_reg_loss(self, rho0: float = 1.0, n_power_iters: int = 5) -> torch.Tensor:
        if self.gate.mode != "scalar":
            device = self.core.omega.device
            return torch.tensor(0.0, device=device)

        α = torch.sigmoid(self.gate.logit_alpha)
        K = self.core.mat(detach=False)
        d = K.shape[0]
        I = torch.eye(d, device=K.device, dtype=K.dtype)
        M = (1.0 - α) * I + α * K

        v = torch.randn(d, device=M.device, dtype=M.dtype)
        v = v / (v.norm() + 1e-9)
        for _ in range(n_power_iters):
            v = M.T @ (M @ v)
            v = v / (v.norm() + 1e-9)

        Mv = M @ v
        r = Mv.norm()
        excess = torch.clamp(r - rho0, min=0.0)
        return excess ** 2


# --------------------------------------------------------------------- #
# eSIKAE                                                                #
# --------------------------------------------------------------------- #
class eSIKAE(nn.Module):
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
        residual_hidden_dim: int | None = None,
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
            noise = self._base_dist.sample((B,)).to(z.device)  # ✅ correct sample_shape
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
        teacher_latents: torch.Tensor | None = None,
        teacher_forcing_prob: float = 0.0,
    ) -> torch.Tensor:
        z_curr = z0
        zs = []

        use_tf = (
            (teacher_latents is not None)
            and (teacher_forcing_prob > 0.0)
            and self.training
        )

        for t in range(steps):
            z_next_model = self.one_step_ahead(z_curr)

            if use_tf:
                z_teacher_t = teacher_latents[:, t, :]
                if teacher_forcing_prob >= 1.0:
                    z_next = z_teacher_t
                else:
                    mask = (
                        torch.rand(
                            z_next_model.shape[0],
                            1,
                            device=z_next_model.device,
                            dtype=z_next_model.dtype,
                        ) < teacher_forcing_prob
                    ).float()
                    z_next = mask * z_teacher_t + (1.0 - mask) * z_next_model
            else:
                z_next = z_next_model

            zs.append(z_next)
            z_curr = z_next

        return torch.stack(zs, dim=1)

    def configure_optimizers(self, lr: float = 1e-3, K_lr: float | None = None, weight_decay: float = 0.0):
        if K_lr is None:
            K_lr = lr
        params_core = [p for n, p in self.named_parameters() if not n.startswith("K.")]
        return torch.optim.Adam(
            [
                {"params": params_core, "lr": lr, "weight_decay": weight_decay},
                {"params": self.K.parameters(), "lr": K_lr, "weight_decay": weight_decay},
            ]
        )

    def spectral_radius(self) -> float | None:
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


if __name__ == "__main__":
    torch.manual_seed(0)
    model = eSIKAE(
        input_dim=8,
        hidden_dim=32,
        n_layers_encoder=2,
        rank=4,
        residual="state",
        n_seasonal_pairs=2,
        use_latent_residual=True,
    )
    x = torch.randn(5, 8)
    x_pred, z, z_next = model(x)
    print("x_pred shape:", x_pred.shape)
    recon = model.decode(model.encode(x))
    print("initial recon MAE:", (x - recon).abs().mean().item())
    if model.spectral_radius() is not None:
        print("spectral radius (mean α):", model.spectral_radius())
    print("seasonal_reg_loss:", model.seasonal_reg_loss().item())
    print("stability_reg_loss:", model.stability_reg_loss().item())
    ortho_loss = model.latent_residual_orthogonal_loss(z)
    print("latent_residual_orthogonal_loss:", ortho_loss.item())
