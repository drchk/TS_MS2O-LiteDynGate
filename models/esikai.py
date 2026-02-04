# esikai.py --------------------------------------------------------------
# Extended Slim Invertible Koopman Auto-Encoder (eSIKAE)
# ----------------------------------------------------------------------
#
#   1. Adaptive Residual Gate (low-cost non-stationarity)
#        • mode="scalar" – 1 learnable logit parameter (as in SIKAE+)
#        • mode="state"  – α(z_t)=σ(wᵀ z_t + b) adds d+1 params
#   2. Closed-form α update (optional faster training for scalar gate)
#   3. Uncertainty-aware decoding via latent sampling
#   4. Spectral diagnostics helpers (radius, eigenvalues)
#   5. Optional seasonal Koopman subspace with learned frequencies
#      and radial regularisation (eigenvalues nudged to |λ|≈1)
#   6. Stability-aware regularisation via approximate spectral radius
#      of (1-α)I + αK when gate_mode="scalar"
#   7. Efficient inverse of residual maps using Woodbury + 2×2 blocks
#      (O(d·r²) instead of O(d³))
#   8. Hybrid latent residual head over Koopman trajectory
#      (ẑ = z + r(z) before decoding)
#   9. NEW: Orthogonality regulariser between r(z) and Kz
#      (residual learns only Koopman-orthogonal corrections)
# ----------------------------------------------------------------------

from __future__ import annotations

import math
import torch
import torch.nn as nn
from torch.distributions.multivariate_normal import MultivariateNormal

from AIKAE.models.NICE import stacked_NICE
from AIKAE.models.RealNVP import stacked_NVP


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

    # — helpers — ----------------------------------------------------- #
    def mat(self, detach: bool = True) -> torch.Tensor:
        """Return the full K = U Vᵀ matrix."""
        M = self.U @ self.V.T
        return M.detach() if detach else M

    # — forward / inverse — ------------------------------------------ #
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Apply K to batch z in R^{B x d}.

        With row-vectors, z_next = z Kᵀ, so we use self.mat().T here.
        """
        K = self.mat(detach=False)  # (d, d)
        return z @ K.T

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        """Pseudo-inverse: z_prev ≈ z · K^{-T} using pinv(K)."""
        K = self.mat(detach=False)
        K_inv = torch.linalg.pinv(K)
        return z @ K_inv.T


# --------------------------------------------------------------------- #
# Seasonal + low-rank Koopman: explicit 2D oscillators                  #
# --------------------------------------------------------------------- #
class SeasonalLowRankK(nn.Module):
    r"""
    Koopman operator with:

      • First 2 * n_seasonal_pairs dims = 2D oscillators
            z_{t+1}^{(i)} = ρ_i R(ω_i) z_t^{(i)}
        where R(ω_i) is a rotation, ρ_i = exp(log_radial_i).

      • Remaining dims updated by a low-rank operator (optional).

    This gives a learned seasonal subspace (oscillatory eigenvalues),
    while the low-rank tail can handle trend / non-seasonal structure.
    """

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

        # Frequencies ω_i (unconstrained) and radial log-scales log ρ_i
        # λ_i = ρ_i e^{± i ω_i}, with ρ_i = exp(log_radial_i)
        self.omega = nn.Parameter(torch.randn(n_seasonal_pairs))
        self.log_radial = nn.Parameter(torch.zeros(n_seasonal_pairs))

        # Remaining dims get a low-rank operator
        remaining_dim = d - 2 * n_seasonal_pairs
        self.remaining_dim = remaining_dim
        if remaining_dim > 0:
            self.lowrank = LowRankK(remaining_dim, r, orthogonal_init)
        else:
            self.lowrank = None

    # — seasonal matrix construction --------------------------------- #
    def mat_seasonal(self) -> torch.Tensor:
        """
        Build the full K matrix explicitly:
          top-left block = block-diagonal (ρ_i R(ω_i))
          bottom-right block = low-rank K on remaining dims.
        """
        device = self.omega.device
        d = self.d
        p = self.n_seasonal_pairs

        K = torch.eye(d, device=device)

        cos = torch.cos(self.omega)          # (p,)
        sin = torch.sin(self.omega)          # (p,)
        radial = torch.exp(self.log_radial)  # (p,)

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

    # — forward ------------------------------------------------------- #
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Apply seasonal rotations on first 2p dims and low-rank map
        on the rest. Works in batch with row-vectors.
        """
        B, D = z.shape
        p = self.n_seasonal_pairs

        # Split seasonal vs remaining
        z_season = z[:, : 2 * p]                     # (B, 2p)
        z_rest = z[:, 2 * p :] if self.remaining_dim > 0 else None

        # Seasonal part: reshape to (B, p, 2) to apply each rotation
        z_season = z_season.view(B, p, 2)

        cos = torch.cos(self.omega).view(1, p, 1)
        sin = torch.sin(self.omega).view(1, p, 1)
        radial = torch.exp(self.log_radial).view(1, p, 1)

        x = z_season[..., 0:1]  # (B, p, 1)
        y = z_season[..., 1:2]  # (B, p, 1)

        x_new = radial * (cos * x - sin * y)
        y_new = radial * (sin * x + cos * y)

        z_season_new = torch.cat([x_new, y_new], dim=-1).view(B, 2 * p)

        if self.remaining_dim > 0:
            z_rest_new = self.lowrank(z_rest)
            return torch.cat([z_season_new, z_rest_new], dim=-1)
        else:
            return z_season_new

    # — regulariser for seasonal eigenvalues -------------------------- #
    def seasonal_reg_loss(self) -> torch.Tensor:
        """
        Penalise deviation of seasonal eigenvalue magnitudes from 1:

          λ_i = exp(log_radial_i) e^{± i ω_i}
          |λ_i| = exp(log_radial_i)

        We encourage log_radial_i ≈ 0 ⇒ |λ_i| ≈ 1 (pure oscillation).
        """
        return (self.log_radial ** 2).mean()

    def seasonal_eigenvalues(self) -> torch.Tensor:
        """
        Return the 2 * n_seasonal_pairs complex eigenvalues of the
        oscillator blocks: λ_i, λ̄_i for i=1..p.
        """
        ρ = torch.exp(self.log_radial)
        ω = self.omega
        eigs_pos = ρ * torch.exp(1j * ω)
        eigs_neg = ρ * torch.exp(-1j * ω)
        return torch.stack([eigs_pos, eigs_neg], dim=-1).reshape(-1)


# --------------------------------------------------------------------- #
# Adaptive residual gate α                                             #
# --------------------------------------------------------------------- #
class AlphaGate(nn.Module):
    """Adaptive blend coefficient α ∈ (0, 1).

    mode="scalar" (default) – single learnable logit parameter (≈ SIKAE+)
    mode="state"  – α(z_t)=σ(wᵀ z_t + b) adds d+1 params; tiny overhead.
    """

    def __init__(self, d: int, mode: str = "scalar"):
        super().__init__()
        mode = mode.lower()
        if mode not in {"scalar", "state"}:
            raise ValueError("mode must be 'scalar' or 'state'")
        self.mode = mode
        if mode == "scalar":
            self.logit_alpha = nn.Parameter(torch.zeros(()))  # α≈0.5
        else:  # state-wise
            self.w = nn.Parameter(torch.randn(d) / math.sqrt(d))
            self.b = nn.Parameter(torch.zeros(()))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Return α with shape (batch, 1)."""
        if self.mode == "scalar":
            α = torch.sigmoid(self.logit_alpha)
            return α.expand(z.shape[0], 1)
        else:
            α = torch.sigmoid(z @ self.w + self.b)  # (batch,)
            return α.unsqueeze(-1)

    def scalar(self) -> float:
        """Return α as python float (scalar mode only)."""
        if self.mode != "scalar":
            raise RuntimeError("scalar() only valid in scalar mode")
        return torch.sigmoid(self.logit_alpha).item()


# --------------------------------------------------------------------- #
# Residual-gated Low-rank Koopman operator                              #
# --------------------------------------------------------------------- #
class ResidualLowRankK(nn.Module):
    """z_{t+1} = (1-α)·z_t + α·Kz_t   with α from :class:`AlphaGate`."""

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

    # — helpers — ----------------------------------------------------- #
    def _blend_matrix(self, α: torch.Tensor) -> torch.Tensor:
        """Return (1-α)I + αK for *scalar* α. Used for diagnostics only."""
        K = self.core.mat(detach=False)
        return (1 - α) * torch.eye(self.d, device=K.device) + α * K

    def spectral_radius(self) -> float:
        """Spectral radius of mean blend (scalar mode only)."""
        if self.gate.mode != "scalar":
            raise RuntimeError("spectral_radius only in scalar mode")
        α = torch.sigmoid(self.gate.logit_alpha).detach()
        M = self._blend_matrix(α)
        eigvals = torch.linalg.eigvals(M)
        return eigvals.abs().max().item()

    # — Woodbury inverse helper (single sample, column form) ---------- #
    def _woodbury_inverse_mul_single(self, y: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        """
        Compute x = M^{-1} y for a *single* sample in column form,
        where M = (1-α)I + α U Vᵀ and y has shape (d,) or (d,1).
        """
        U = self.core.U   # (d, r)
        V = self.core.V   # (d, r)
        d, r = U.shape

        if y.ndim == 1:
            Y = y.unsqueeze(1)    # (d,1)
        else:
            Y = y                # (d,1)

        one_minus_alpha = 1.0 - alpha
        one_minus_alpha = torch.clamp(one_minus_alpha, min=1e-6)
        Dinv = 1.0 / one_minus_alpha

        U_tilde = alpha * U              # (d,r)

        DinvY = Dinv * Y                 # (d,1)
        DinvU = Dinv * U_tilde           # (d,r)

        Gram = torch.eye(r, device=Y.device, dtype=Y.dtype) + V.T @ DinvU  # (r,r)
        RHS = V.T @ DinvY                # (r,1)

        Z = torch.linalg.solve(Gram, RHS)  # (r,1)
        term = DinvU @ Z                   # (d,1)
        X = DinvY - term                   # (d,1)

        return X.squeeze(1) if y.ndim == 1 else X

    # — forward / inverse — ------------------------------------------ #
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        α = self.gate(z)  # (batch,1)
        return (1 - α) * z + α * self.core(z)

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        """
        Invert residual map using Woodbury.

        We want z_prev such that z_prev Mᵀ ≈ z, where
            M = (1-α)I + α U Vᵀ.

        Implemented as:
            z_prev[i]ᵀ = M_i^{-1} z[i]ᵀ
        """
        B, d = z.shape
        assert d == self.d

        # scalar gate: fully vectorised Woodbury
        if self.gate.mode == "scalar":
            alpha = torch.sigmoid(self.gate.logit_alpha)  # scalar

            U = self.core.U
            V = self.core.V
            d, r = U.shape

            Y = z.transpose(0, 1)  # (d,B)

            one_minus_alpha = 1.0 - alpha
            one_minus_alpha = torch.clamp(one_minus_alpha, min=1e-6)
            Dinv = 1.0 / one_minus_alpha

            U_tilde = alpha * U

            DinvY = Dinv * Y           # (d,B)
            DinvU = Dinv * U_tilde     # (d,r)

            Gram = torch.eye(r, device=z.device, dtype=z.dtype) + V.T @ DinvU  # (r,r)
            RHS = V.T @ DinvY          # (r,B)

            Z = torch.linalg.solve(Gram, RHS)  # (r,B)
            term = DinvU @ Z                  # (d,B)
            X = DinvY - term                  # (d,B)

            return X.transpose(0, 1)          # (B,d)

        # state gate: per-sample Woodbury (still O(d r²), no d³)
        else:
            alphas = self.gate(z).squeeze(-1)   # (B,)
            xs = []
            for i in range(B):
                y_i = z[i]                     # (d,)
                alpha_i = alphas[i]
                x_i = self._woodbury_inverse_mul_single(y_i, alpha_i)
                xs.append(x_i.unsqueeze(0))
            return torch.cat(xs, dim=0)        # (B,d)

    # — optional closed-form α update (scalar mode) ------------------- #
    @torch.no_grad()
    def closed_form_alpha(self, z: torch.Tensor, z_target: torch.Tensor) -> float:
        """Return analytic α* that minimises ‖(1-α)z + αKz − z_target‖²."""
        if self.gate.mode != "scalar":
            raise RuntimeError("closed_form_alpha only in scalar mode")
        Kz = self.core(z)
        num = ((z - Kz) * (z - z_target)).sum()
        denom = ((z - Kz) ** 2).sum() + 1e-9
        return (num / denom).clamp(0.0, 1.0).item()

    def update_alpha(self, α_star: float, lr: float = 1e-2):
        """Gradient-free, moving-average update of logit α toward α*."""
        if self.gate.mode != "scalar":
            return
        α_current = torch.sigmoid(self.gate.logit_alpha).item()
        α_new = (1 - lr) * α_current + lr * α_star
        self.gate.logit_alpha.data.copy_(torch.logit(torch.tensor(α_new)))

    # — stability regulariser (scalar mode only) ---------------------- #
    def stability_reg_loss(self, rho0: float = 1.0, n_power_iters: int = 5) -> torch.Tensor:
        """
        Differentiable stability regulariser for scalar gate mode:

            M = (1-α) I + α K
            r ≈ largest singular value of M  (≥ spectral radius)

        Penalty = max(0, r - rho0)^2.
        """
        if self.gate.mode != "scalar":
            device = self.core.U.device
            return torch.tensor(0.0, device=device)

        α = torch.sigmoid(self.gate.logit_alpha)  # scalar with grad
        K = self.core.mat(detach=False)           # (d,d) with grad
        d = K.shape[0]
        I = torch.eye(d, device=K.device, dtype=K.dtype)
        M = (1.0 - α) * I + α * K                 # (d,d)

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
    """
    Residual-gated seasonal + low-rank Koopman:

        z_{t+1} = (1-α_t) z_t + α_t K_seasonal z_t

    where K_seasonal has explicit 2D oscillator blocks plus a low-rank
    tail, and α_t comes from :class:`AlphaGate`.
    """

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

    # helpers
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

    # --- seasonal 2×2 block inverse for scalar gate ----------------- #
    def _invert_seasonal_block_scalar(self, z_season: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        """
        Invert M_season = (1-α)I_2p + α B on seasonal block, scalar α.
        z_season: (B, 2p) -> returns (B, 2p)
        """
        B, two_p = z_season.shape
        p = self.core.n_seasonal_pairs
        assert two_p == 2 * p

        z_season = z_season.view(B, p, 2)    # (B,p,2)

        cos = torch.cos(self.core.omega)     # (p,)
        sin = torch.sin(self.core.omega)     # (p,)
        radial = torch.exp(self.core.log_radial)  # (p,)

        alpha = alpha.to(z_season.device)
        # scalars per pair
        a = (1.0 - alpha) + alpha * radial * cos  # (p,)
        kappa = alpha * radial * sin              # (p,)

        # reshape for broadcasting over batch
        a = a.view(1, p)       # (1,p)
        kappa = kappa.view(1, p)
        det = a * a + kappa * kappa + 1e-9   # (1,p)

        y1 = z_season[..., 0]  # (B,p)
        y2 = z_season[..., 1]  # (B,p)

        x1 = (a * y1 + kappa * y2) / det
        x2 = (-kappa * y1 + a * y2) / det

        x_season = torch.stack([x1, x2], dim=-1).view(B, 2 * p)
        return x_season

    # --- seasonal 2×2 block inverse for single sample ---------------- #
    def _invert_seasonal_block_single(self, y_season: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        """
        Single-sample inversion on seasonal block.
        y_season: (2p,) -> returns (2p,)
        """
        two_p = y_season.shape[0]
        p = self.core.n_seasonal_pairs
        assert two_p == 2 * p

        cos = torch.cos(self.core.omega)     # (p,)
        sin = torch.sin(self.core.omega)     # (p,)
        radial = torch.exp(self.core.log_radial)  # (p,)

        alpha = alpha.to(y_season.device)
        a = (1.0 - alpha) + alpha * radial * cos   # (p,)
        kappa = alpha * radial * sin               # (p,)
        det = a * a + kappa * kappa + 1e-9         # (p,)

        y_season = y_season.view(p, 2)    # (p,2)
        y1 = y_season[:, 0]              # (p,)
        y2 = y_season[:, 1]              # (p,)

        x1 = (a * y1 + kappa * y2) / det
        x2 = (-kappa * y1 + a * y2) / det

        x_season = torch.stack([x1, x2], dim=-1).view(2 * p)
        return x_season

    # --- Woodbury for low-rank tail (single sample) ------------------ #
    def _woodbury_inverse_tail_single(self, y_rest: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        """
        Compute x_rest = M_tail^{-1} y_rest where
          M_tail = (1-α)I_m + α U Vᵀ   on the remaining dims.
        y_rest: (m,) -> returns (m,)
        """
        lowrank = self.core.lowrank
        U = lowrank.U  # (m,r)
        V = lowrank.V  # (m,r)
        m, r = U.shape

        if y_rest.ndim == 1:
            Y = y_rest.unsqueeze(1)   # (m,1)
        else:
            Y = y_rest

        alpha = alpha.to(Y.device)
        one_minus_alpha = 1.0 - alpha
        one_minus_alpha = torch.clamp(one_minus_alpha, min=1e-6)
        Dinv = 1.0 / one_minus_alpha

        U_tilde = alpha * U

        DinvY = Dinv * Y          # (m,1)
        DinvU = Dinv * U_tilde    # (m,r)

        Gram = torch.eye(r, device=Y.device, dtype=Y.dtype) + V.T @ DinvU  # (r,r)
        RHS = V.T @ DinvY        # (r,1)

        Z = torch.linalg.solve(Gram, RHS)  # (r,1)
        term = DinvU @ Z                   # (m,1)
        X = DinvY - term                   # (m,1)

        return X.squeeze(1) if y_rest.ndim == 1 else X

    # --- forward / inverse ------------------------------------------ #
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        α = self.gate(z)  # (batch,1)
        return (1 - α) * z + α * self.core(z)

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        """
        Invert residual seasonal map using block structure:

          M = diag(M_season, M_tail)
          M_season = (1-α)I_2p + α B   (2×2 oscillators)
          M_tail   = (1-α)I_m + α U Vᵀ (low-rank tail)

        Uses exact 2×2 inverses for seasonal block and Woodbury for tail.
        """
        B, d = z.shape
        assert d == self.d
        p = self.core.n_seasonal_pairs
        m = self.core.remaining_dim
        two_p = 2 * p

        # scalar gate: vectorised inversion
        if self.gate.mode == "scalar":
            alpha = torch.sigmoid(self.gate.logit_alpha)

            z_season = z[:, :two_p] if p > 0 else None
            z_rest = z[:, two_p:] if m > 0 else None

            if p > 0:
                x_season = self._invert_seasonal_block_scalar(z_season, alpha)
            else:
                x_season = None

            if m > 0 and self.core.lowrank is not None:
                lowrank = self.core.lowrank
                U = lowrank.U
                V = lowrank.V
                m, r = U.shape

                Y = z_rest.transpose(0, 1)  # (m,B)

                alpha = alpha.to(Y.device)
                one_minus_alpha = 1.0 - alpha
                one_minus_alpha = torch.clamp(one_minus_alpha, min=1e-6)
                Dinv = 1.0 / one_minus_alpha

                U_tilde = alpha * U

                DinvY = Dinv * Y           # (m,B)
                DinvU = Dinv * U_tilde     # (m,r)

                Gram = torch.eye(r, device=Y.device, dtype=Y.dtype) + V.T @ DinvU  # (r,r)
                RHS = V.T @ DinvY          # (r,B)

                Z = torch.linalg.solve(Gram, RHS)  # (r,B)
                term = DinvU @ Z                  # (m,B)
                X_tail = DinvY - term             # (m,B)

                x_rest = X_tail.transpose(0, 1)   # (B,m)
            else:
                x_rest = None

            if p > 0 and m > 0:
                return torch.cat([x_season, x_rest], dim=-1)
            elif p > 0:
                return x_season
            else:
                return x_rest

        # state gate: per-sample inversion (still O(d r²))
        else:
            alphas = self.gate(z).squeeze(-1)  # (B,)
            xs = []
            for i in range(B):
                y_i = z[i]                     # (d,)
                alpha_i = alphas[i]

                if p > 0:
                    y_season_i = y_i[:two_p]
                    x_season_i = self._invert_seasonal_block_single(y_season_i, alpha_i)
                else:
                    x_season_i = y_i.new_zeros(0)

                if m > 0 and self.core.lowrank is not None:
                    y_rest_i = y_i[two_p:]
                    x_rest_i = self._woodbury_inverse_tail_single(y_rest_i, alpha_i)
                    x_i = torch.cat([x_season_i, x_rest_i], dim=0)
                else:
                    x_i = x_season_i

                xs.append(x_i.unsqueeze(0))

            return torch.cat(xs, dim=0)  # (B,d)

    # propagate seasonal regulariser
    def seasonal_reg_loss(self) -> torch.Tensor:
        return self.core.seasonal_reg_loss()

    # stability regulariser, same idea as ResidualLowRankK
    def stability_reg_loss(self, rho0: float = 1.0, n_power_iters: int = 5) -> torch.Tensor:
        """
        Stability regulariser as in ResidualLowRankK, but with seasonal K.
        Only defined for scalar gate mode.
        """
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
    """**eSIKAE** – Extended Slim Invertible Koopman Auto-Encoder.

    Extras are controlled by arguments; setting them to defaults
    reproduces original SIKAE behaviour (except for class name).
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        n_layers_encoder: int = 3,
        rank: int = 16,
        residual: bool | str = "scalar",  # False | "scalar" | "state"
        share_coup: bool = True,
        even_odd: bool = False,
        flow: str = "RNVP",
        device: str = "cpu",
        # compatibility with original SIKAE
        positive_nonlin = torch.abs,
        bounded: bool = False,
        # NEW: seasonal Koopman subspace
        n_seasonal_pairs: int = 0,
        # NEW: hybrid latent residual head on decode path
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

        # — invertible encoder — ------------------------------------- #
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

        # optional weight sharing
        if share_coup:
            attr = "coupling" if hasattr(self.invertible_encoder, "coupling") else "bijectors"
            blocks = getattr(self.invertible_encoder, attr)
            shared = blocks[0]
            setattr(self.invertible_encoder, attr, nn.ModuleList([shared] * n_layers_encoder))

        # — Koopman dynamics — --------------------------------------- #
        if n_seasonal_pairs > 0:
            # Seasonal + low-rank Koopman core
            if residual:
                mode = residual if isinstance(residual, str) else "scalar"
                self.K = ResidualSeasonalK(self.latent_dim, rank, n_seasonal_pairs, mode).to(device)
            else:
                self.K = SeasonalLowRankK(self.latent_dim, rank, n_seasonal_pairs).to(device)
        else:
            # Pure low-rank Koopman core
            if residual:
                mode = residual if isinstance(residual, str) else "scalar"
                self.K = ResidualLowRankK(self.latent_dim, rank, mode).to(device)
            else:
                self.K = LowRankK(self.latent_dim, rank).to(device)

        # --- NEW: latent residual head (hybrid Koopman + AR) -------- #
        if self.use_latent_residual:
            h = residual_hidden_dim or self.latent_dim
            self.residual_head = nn.Sequential(
                nn.Linear(self.latent_dim, h),
                nn.ReLU(),
                nn.Linear(h, self.latent_dim),
            )
            # Start as near-identity: last layer = 0 => z + 0 initially
            nn.init.zeros_(self.residual_head[-1].weight)
            nn.init.zeros_(self.residual_head[-1].bias)
        else:
            self.residual_head = None

        # save base distribution for sampling
        self._base_dist = base_dist

    # — internal helper: apply latent residual ----------------------- #
    def _apply_latent_residual(self, z: torch.Tensor) -> torch.Tensor:
        """
        Hybrid latent head:
          z_hat = z + r(z),
        where r is a small MLP. If disabled or None, returns z.
        """
        if (not self.use_latent_residual) or (self.residual_head is None):
            return z
        return z + self.residual_head(z)

    # — encode / decode — ------------------------------------------- #
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z, _ = self.invertible_encoder(x)
        return z

    def decode(self, z: torch.Tensor, use_residual: bool = True) -> torch.Tensor:
        """
        Decode latent z to x.

        If use_residual=True (default), apply the hybrid latent residual
        head z -> z + r(z) *before* inverting the flow. This means:

            • During forecasting: decode(K^k φ(x_t)) gets an extra
              non-linear correction in latent.
            • At initialisation, r ≈ 0 so behaviour is identical to
              the original pure-flow decode.

        You can call decode(z, use_residual=False) if you ever want the
        raw inverse flow without the residual correction.
        """
        if use_residual:
            z = self._apply_latent_residual(z)
        return self.invertible_encoder.inverse(z)

    def sample_decode(self, z: torch.Tensor, n_samples: int = 20) -> torch.Tensor:
        """Return *n_samples* decoded trajectories for uncertainty bands."""
        x_samples = []
        for _ in range(n_samples):
            noise = self._base_dist.sample(z.shape[0]).to(z.device)
            z_noisy = z + noise
            z_noisy = self._apply_latent_residual(z_noisy)
            x_samples.append(self.invertible_encoder.inverse(z_noisy))
        return torch.stack(x_samples, 0)  # (n_samples, batch, dim)

    # — single-step dynamics — -------------------------------------- #
    def one_step_ahead(self, z: torch.Tensor) -> torch.Tensor:
        return self.K(z)

    def forward(self, x: torch.Tensor):
        z = self.encode(x)
        z_next = self.one_step_ahead(z)
        # forward decode uses the *hybrid* path by default
        x_next = self.decode(z_next, use_residual=True)
        return x_next, z, z_next

    # --- NEW: orthogonality regulariser between r(z) and Kz -------- #
    def latent_residual_orthogonal_loss(
        self,
        z: torch.Tensor,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        """
        Enforce that the latent residual r(z) is (approximately)
        orthogonal to the Koopman update Kz.

            r(z) = residual_head(z)
            Kz   = one_step_ahead(z)

        We minimise the squared cosine between r(z) and Kz:

            cosθ = <r_norm, Kz_norm>
            loss = E[ cosθ^2 ]

        Implementation detail:
        - Gradients flow into residual_head.
        - Kz is detached so the Koopman operator itself is not
          distorted by this term (it keeps modelling the "linear"
          part, residual learns the nonlinear correction).
        """
        if (not self.use_latent_residual) or (self.residual_head is None):
            return torch.tensor(0.0, device=z.device)

        # residual branch
        r = self.residual_head(z)            # [N, d]
        # Koopman branch (detached to avoid messing with K)
        with torch.no_grad():
            kz = self.one_step_ahead(z)      # [N, d]

        # normalise vectors
        r_norm = r / (r.norm(dim=-1, keepdim=True) + eps)
        kz_norm = kz / (kz.norm(dim=-1, keepdim=True) + eps)

        cos_theta = (r_norm * kz_norm).sum(dim=-1)   # [N]
        loss = (cos_theta ** 2).mean()
        return loss

    # --- latent rollout with optional teacher forcing --------------- #
    def latent_rollout(
        self,
        z0: torch.Tensor,
        steps: int,
        teacher_latents: torch.Tensor | None = None,
        teacher_forcing_prob: float = 0.0,
    ) -> torch.Tensor:
        """
        Roll out Koopman dynamics in latent space with optional
        teacher forcing.

        Args
        ----
        z0 : [N, d]
            Initial latent state (flattened batch).
        steps : int
            Number of Koopman steps to roll out.
        teacher_latents : [N, steps, d] or None
            Encoded "ground-truth" latents φ(x_{t+k}) for k=1..steps.
            If provided and teacher_forcing_prob > 0, we randomly
            replace model rollouts with these during training.
        teacher_forcing_prob : float
            Probability p of using the teacher latent at each step
            (per sample). If 0.0, pure rollout. If 1.0, full teacher.

        Returns
        -------
        z_roll : [N, steps, d]
            Latent trajectory.
        """
        z_curr = z0
        zs = []

        use_tf = (
            (teacher_latents is not None)
            and (teacher_forcing_prob > 0.0)
            and self.training
        )

        for t in range(steps):
            z_next_model = self.one_step_ahead(z_curr)  # [N, d]

            if use_tf:
                z_teacher_t = teacher_latents[:, t, :]  # [N, d]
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

        return torch.stack(zs, dim=1)  # [N, steps, d]

    # — optimiser helper — ------------------------------------------ #
    def configure_optimizers(
        self,
        lr: float = 1e-3,
        K_lr: float | None = None,
        weight_decay: float = 0.0,
    ):
        if K_lr is None:
            K_lr = lr
        params_core = [p for n, p in self.named_parameters() if not n.startswith("K.")]
        opt = torch.optim.Adam(
            [
                {"params": params_core, "lr": lr, "weight_decay": weight_decay},
                {"params": self.K.parameters(), "lr": K_lr, "weight_decay": weight_decay},
            ]
        )
        return opt

    # — diagnostics / regularisers — -------------------------------- #
    def spectral_radius(self) -> float | None:
        if hasattr(self.K, "spectral_radius"):
            return self.K.spectral_radius()
        return None

    def seasonal_reg_loss(self) -> torch.Tensor:
        """
        Regulariser for seasonal eigenvalues. Returns a scalar tensor
        (0.0 if no seasonal structure). Use in training as:

            loss = loss_pred + λ_season * model.seasonal_reg_loss()
        """
        if hasattr(self.K, "seasonal_reg_loss"):
            return self.K.seasonal_reg_loss()
        if hasattr(self.K, "core") and hasattr(self.K.core, "seasonal_reg_loss"):
            return self.K.core.seasonal_reg_loss()
        return torch.tensor(0.0, device=self.device)

    def stability_reg_loss(self, rho0: float = 1.0, n_power_iters: int = 5) -> torch.Tensor:
        """
        Stability regulariser on the residual operator (1-α)I + αK.

        Returns 0 if the underlying K does not implement
        stability_reg_loss (e.g. non-residual or non-scalar-gate cases).

        Use in training as:

            loss = loss_pred
                   + λ_season   * model.seasonal_reg_loss()
                   + λ_stab     * model.stability_reg_loss()
        """
        if hasattr(self.K, "stability_reg_loss"):
            return self.K.stability_reg_loss(rho0=rho0, n_power_iters=n_power_iters)
        if hasattr(self.K, "core") and hasattr(self.K.core, "stability_reg_loss"):
            return self.K.core.stability_reg_loss(rho0=rho0, n_power_iters=n_power_iters)
        return torch.tensor(0.0, device=self.device)


# --------------------------------------------------------------------- #
# Sanity check                                                          #
# --------------------------------------------------------------------- #
if __name__ == "__main__":
    torch.manual_seed(0)
    model = eSIKAE(
        input_dim=8,
        hidden_dim=32,
        n_layers_encoder=2,
        rank=4,
        residual="scalar",
        n_seasonal_pairs=2,  # 4 dims used as oscillators
        use_latent_residual=True,
    )
    x = torch.randn(5, 8)
    x_pred, z, z_next = model(x)
    print("x_pred shape:", x_pred.shape)
    # Note: decode() now uses latent residual head (initially zero)
    recon = model.decode(model.encode(x))
    print("initial recon MAE:", (x - recon).abs().mean().item())
    if model.spectral_radius() is not None:
        print("spectral radius (mean α):", model.spectral_radius())
    print("seasonal_reg_loss:", model.seasonal_reg_loss().item())
    print("stability_reg_loss:", model.stability_reg_loss().item())
    # simple orthogonality loss sanity check
    ortho_loss = model.latent_residual_orthogonal_loss(z)
    print("latent_residual_orthogonal_loss:", ortho_loss.item())
