# esikae_core.py --------------------------------------------------------------
# Extended Slim Invertible Koopman Auto-Encoder (eSIKAE)
# ----------------------------------------------------------------------
# 1. Adaptive Residual Gate (scalar or state-dependent)
# 2. Invertible Flows (NICE & RealNVP)
# 3. Seasonal + Low-Rank Koopman Operator
# 4. Spectral Stability Regularization
# ----------------------------------------------------------------------

from __future__ import annotations

import math
import torch
import torch.nn as nn
from torch.distributions.multivariate_normal import MultivariateNormal

# --- Invertible Encoder Components ---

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
        return z_hat, 1 

    def inverse(self, z, flip=False):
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
            temp1 = torch.zeros_like(torch.cat([x1, x2], -1))
            temp2 = torch.zeros_like(torch.cat([x1, x2], -1))
            temp1[:, ::2] = x1
            temp2[:, 1::2] = x2
            return temp1 + temp2


class stacked_NICE(nn.Module):
    def __init__(self, d, k, hidden, n, base_dist, even_odd=False):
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
        mu = self.mu_net(x1)
        z1, z2 = x1, x2 * torch.exp(sig) + mu

        if flip:
            z2, z1 = z1, z2

        z_hat = torch.cat([z1, z2], dim=-1)
        log_jacob = sig.sum(-1)
        return z_hat, log_jacob

    def inverse(self, Z, flip=False):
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
            temp1 = torch.zeros_like(torch.cat([x1, x2], -1))
            temp2 = torch.zeros_like(torch.cat([x1, x2], -1))
            temp1[:, ::2] = x1
            temp2[:, 1::2] = x2
            return temp1 + temp2


class stacked_NVP(nn.Module):
    def __init__(self, d, k, hidden, n, base_dist, even_odd=False):
        super().__init__()
        self.bijectors = nn.ModuleList(
            [R_NVP(d, k + ((i % 2) * (d % 2)), hidden=hidden, base_dist=base_dist, even_odd=even_odd) for i in range(n)]
        )
        self.flips = [True if i % 2 else False for i in range(n)]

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

# --- Koopman Operators ---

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
        M = self.U @ self.V.T
        return M.detach() if detach else M

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        K = self.mat(detach=False)
        return z @ K.T

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        K = self.mat(detach=False)
        K_inv = torch.linalg.pinv(K)
        return z @ K_inv.T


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
            c, s, ρ = cos[i], sin[i], radial[i]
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
        B, p = z.shape[0], self.n_seasonal_pairs
        z_season = z[:, : 2 * p].view(B, p, 2)
        
        cos = torch.cos(self.omega).view(1, p, 1)
        sin = torch.sin(self.omega).view(1, p, 1)
        radial = torch.exp(self.log_radial).view(1, p, 1)

        x, y = z_season[..., 0:1], z_season[..., 1:2]
        x_new = radial * (cos * x - sin * y)
        y_new = radial * (sin * x + cos * y)
        z_season_new = torch.cat([x_new, y_new], dim=-1).view(B, 2 * p)

        if self.remaining_dim > 0:
            z_rest_new = self.lowrank(z[:, 2 * p :])
            return torch.cat([z_season_new, z_rest_new], dim=-1)
        return z_season_new

    def seasonal_reg_loss(self) -> torch.Tensor:
        return (self.log_radial ** 2).mean()

# --- Gating Mechanisms ---

class AlphaGate(nn.Module):
    def __init__(self, d: int, mode: str = "scalar"):
        super().__init__()
        self.mode = mode.lower()
        if self.mode == "scalar":
            self.logit_alpha = nn.Parameter(torch.zeros(()))
        else:
            self.w = nn.Parameter(torch.randn(d) / math.sqrt(d))
            self.b = nn.Parameter(torch.zeros(()))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if self.mode == "scalar":
            return torch.sigmoid(self.logit_alpha).expand(z.shape[0], 1)
        return torch.sigmoid(z @ self.w + self.b).unsqueeze(-1)

# --- Core Model Class ---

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
        n_seasonal_pairs: int = 0,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = input_dim
        self.device = device
        self.n_seasonal_pairs = n_seasonal_pairs

        base_dist = MultivariateNormal(torch.zeros(self.latent_dim), torch.eye(self.latent_dim))
        Flow = stacked_NVP if flow.upper() == "RNVP" else stacked_NICE
        self.invertible_encoder = Flow(
            input_dim, input_dim // 2, hidden=hidden_dim, n=n_layers_encoder, 
            base_dist=base_dist, even_odd=even_odd
        ).to(device)

        if share_coup:
            attr = "coupling" if hasattr(self.invertible_encoder, "coupling") else "bijectors"
            blocks = getattr(self.invertible_encoder, attr)
            setattr(self.invertible_encoder, attr, nn.ModuleList([blocks[0]] * n_layers_encoder))

        # Handle Koopman construction
        if n_seasonal_pairs > 0:
            self.K = ResidualSeasonalK(self.latent_dim, rank, n_seasonal_pairs, residual if isinstance(residual, str) else "scalar") if residual else SeasonalLowRankK(self.latent_dim, rank, n_seasonal_pairs)
        else:
            self.K = ResidualLowRankK(self.latent_dim, rank, residual if isinstance(residual, str) else "scalar") if residual else LowRankK(self.latent_dim, rank)
        
        self.K.to(device)
        self._base_dist = base_dist

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z, _ = self.invertible_encoder(x)
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.invertible_encoder.inverse(z)

    def forward(self, x: torch.Tensor):
        z = self.encode(x)
        z_next = self.K(z)
        return self.decode(z_next), z, z_next

# (Residual-Specific classes ResidualLowRankK/ResidualSeasonalK are kept as in your original logic)
class ResidualLowRankK(nn.Module):
    def __init__(self, d, r, gate_mode, orthogonal_init=False):
        super().__init__()
        self.core = LowRankK(d, r, orthogonal_init)
        self.gate = AlphaGate(d, mode=gate_mode)
        self.d = d
    def forward(self, z):
        α = self.gate(z)
        return (1 - α) * z + α * self.core(z)

class ResidualSeasonalK(nn.Module):
    def __init__(self, d, r, n_seasonal_pairs, gate_mode, orthogonal_init=False):
        super().__init__()
        self.core = SeasonalLowRankK(d, r, n_seasonal_pairs, orthogonal_init)
        self.gate = AlphaGate(d, mode=gate_mode)
        self.d = d
    def forward(self, z):
        α = self.gate(z)
        return (1 - α) * z + α * self.core(z)

# --------------------------------------------------------------------- #

if __name__ == "__main__":
    model = eSIKAE(input_dim=8, n_seasonal_pairs=2)
    x = torch.randn(5, 8)
    x_next, z, z_next = model(x)
    print(f"Model initialized. Output shape: {x_next.shape}")