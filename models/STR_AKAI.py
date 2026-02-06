# AIKAE/models/STR_AKAI.py
# ------------------------------------------------------------
# Speed-only updates (no behavior / math change):
#   ✅ STRKoopmanLayer.forward_mul(): no block_diag/diag materialization
#   ✅ STRKoopmanLayer.inverse_mul(): no block_diag/diag materialization
#   ✅ forward_n_remember() in STR_AKAI + STR_AKAI_RFF: preallocated tensor (no list+cat)
# Also: ✅ No external AIKAE imports — NICE + RealNVP stacks included inline
# ------------------------------------------------------------

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.multivariate_normal import MultivariateNormal


# ============================================================
#                 NICE (inline)
# ============================================================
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
        return z_hat, torch.zeros_like(x[:, 0])  # logdet = 0 for additive coupling

    def inverse(self, z, flip: bool = False):
        if not self.even_odd:
            z1, z2 = z[:, : z.shape[1] // 2], z[:, z.shape[1] // 2 :]
        else:
            # if even_odd, z is stored interleaved; split same way as forward
            z1, z2 = z[:, ::2], z[:, 1::2]

        if flip:
            z2, z1 = z1, z2

        x1 = z1
        x2 = z2 - self.net(z1)

        if flip:
            x2, x1 = x1, x2

        if not self.even_odd:
            return torch.cat([x1, x2], dim=-1)
        else:
            out = torch.zeros_like(z)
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
        # NICE has unit Jacobian determinant (additive coupling) => logdet = 0
        for bijector, f in zip(self.bijectors, self.flips):
            x, _ = bijector(x, flip=f)
        return x, torch.zeros_like(x[:, 0])

    def inverse(self, z):
        for bijector, f in zip(reversed(self.bijectors), reversed(self.flips)):
            z = bijector.inverse(z, flip=f)
        return z


# ============================================================
#                 RealNVP (inline)
# ============================================================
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
        if not self.even_odd:
            z1, z2 = Z[:, : Z.shape[1] // 2], Z[:, Z.shape[1] // 2 :]
        else:
            z1, z2 = Z[:, ::2], Z[:, 1::2]

        if flip:
            z2, z1 = z1, z2

        x1 = z1
        x2 = (z2 - self.mu_net(z1)) * torch.exp(-self.sig_net(z1))

        if flip:
            x2, x1 = x1, x2

        if not self.even_odd:
            return torch.cat([x1, x2], dim=-1)
        else:
            out = torch.zeros_like(Z)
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
        self.base_dist = base_dist

    def forward(self, x):
        log_jacobs = []
        for bijector, flip in zip(self.bijectors, self.flips):
            x, lj = bijector(x, flip=flip)
            log_jacobs.append(lj)
        return x, torch.stack(log_jacobs, dim=0).sum(dim=0)

    def inverse(self, z):
        for bijector, flip in zip(reversed(self.bijectors), reversed(self.flips)):
            z = bijector.inverse(z, flip=flip)
        return z


# ============================================================
#               Seasonal–Trend–Residual Koopman
# ============================================================
class STRKoopmanLayer(nn.Module):
    """
    Block-diagonal Koopman operator:
        K = blkdiag(K_S, K_T, K_R)

    NOTE (speed): forward_mul/inverse_mul are implemented without materializing
    K_S/K_T/K_R, but the K() / _K_* builders remain for inspection/analysis.
    """

    def __init__(
        self,
        dS: int,
        dT: int,
        dR: int,
        init_rho: float = 1.0,
        trend_scale: float = 1e-2,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        assert dS % 2 == 0, "dS must be even (pairs form 2x2 rotations)."
        self.dS, self.dT, self.dR = int(dS), int(dT), int(dR)
        self.m = self.dS // 2
        self.trend_scale = float(trend_scale)
        self.device = device

        self.theta = nn.Parameter(torch.zeros(self.m, device=device, dtype=dtype))
        self.rho = nn.Parameter(torch.full((self.m,), float(init_rho), device=device, dtype=dtype))

        self.trend_log_delta = nn.Parameter(torch.full((self.dT,), -4.0, device=device, dtype=dtype))
        self.resid_logit = nn.Parameter(torch.zeros(self.dR, device=device, dtype=dtype))

    # ---- block builders (inspection/debug only) -------------------------------
    def _K_S(self) -> torch.Tensor:
        if self.dS == 0:
            return torch.zeros((0, 0), device=self.device, dtype=self.theta.dtype)
        blocks = []
        for th, rh in zip(self.theta, self.rho):
            c, s = torch.cos(th), torch.sin(th)
            R = torch.stack([torch.stack([c, -s]), torch.stack([s, c])])
            blocks.append(rh * R)
        return torch.block_diag(*blocks)

    def _K_T(self) -> torch.Tensor:
        if self.dT == 0:
            return torch.zeros((0, 0), device=self.device, dtype=self.theta.dtype)
        delta = F.softplus(self.trend_log_delta) * self.trend_scale
        return torch.diag(1.0 + delta)

    def _K_R(self) -> torch.Tensor:
        if self.dR == 0:
            return torch.zeros((0, 0), device=self.device, dtype=self.theta.dtype)
        lam = torch.tanh(self.resid_logit)
        return torch.diag(lam)

    def K(self) -> torch.Tensor:
        return torch.block_diag(self._K_S(), self._K_T(), self._K_R())

    # ---- multiplies (FAST) ---------------------------------------------------
    def forward_mul(self, z: torch.Tensor) -> torch.Tensor:
        B = z.size(0)
        dS, dT, dR = self.dS, self.dT, self.dR

        zS = z[:, :dS] if dS else z.new_zeros((B, 0))
        zT = z[:, dS:dS + dT] if dT else z.new_zeros((B, 0))
        zR = z[:, dS + dT:dS + dT + dR] if dR else z.new_zeros((B, 0))

        if dS:
            m = self.m
            zS2 = zS.view(B, m, 2)
            x, y = zS2[..., 0], zS2[..., 1]

            c = torch.cos(self.theta).view(1, m)
            s = torch.sin(self.theta).view(1, m)
            rho = self.rho.view(1, m)

            x_new = rho * (c * x - s * y)
            y_new = rho * (s * x + c * y)
            outS = torch.stack([x_new, y_new], dim=-1).view(B, dS)
        else:
            outS = zS

        if dT:
            delta = F.softplus(self.trend_log_delta) * self.trend_scale
            outT = zT * (1.0 + delta)
        else:
            outT = zT

        if dR:
            outR = zR * torch.tanh(self.resid_logit)
        else:
            outR = zR

        return torch.cat([outS, outT, outR], dim=-1)

    def inverse_mul(self, y: torch.Tensor) -> torch.Tensor:
        B = y.size(0)
        dS, dT, dR = self.dS, self.dT, self.dR

        yS = y[:, :dS] if dS else y.new_zeros((B, 0))
        yT = y[:, dS:dS + dT] if dT else y.new_zeros((B, 0))
        yR = y[:, dS + dT:dS + dT + dR] if dR else y.new_zeros((B, 0))

        if dS:
            m = self.m
            yS2 = yS.view(B, m, 2)
            y1, y2 = yS2[..., 0], yS2[..., 1]

            rho = self.rho.clamp_min(1e-6).view(1, m)
            c = torch.cos(self.theta).view(1, m)
            s = torch.sin(self.theta).view(1, m)

            x1 = (c * y1 + s * y2) / rho
            x2 = (-s * y1 + c * y2) / rho
            xS = torch.stack([x1, x2], dim=-1).view(B, dS)
        else:
            xS = yS

        if dT:
            delta = F.softplus(self.trend_log_delta) * self.trend_scale
            xT = yT * (1.0 / (1.0 + delta))
        else:
            xT = yT

        if dR:
            lam = torch.tanh(self.resid_logit)
            eps = 1e-3
            lam = lam.sign() * lam.abs().clamp_min(eps)
            xR = yR / lam
        else:
            xR = yR

        return torch.cat([xS, xT, xR], dim=-1)

    def losses(self, periods: list[int] | None = None, w_season: float = 0.0, w_trend: float = 0.0):
        reg: dict[str, torch.Tensor] = {}
        if w_season > 0 and self.dS and periods:
            rho = self.rho.clamp_min(1e-6)
            theta = self.theta
            loss_s = torch.zeros((), device=theta.device, dtype=theta.dtype)
            for P in periods:
                P_int = int(P)
                rhoP = rho.pow(P_int)
                cosPt = torch.cos(theta * P_int)
                per_block = 2.0 * (rhoP ** 2) + 2.0 - 4.0 * rhoP * cosPt
                loss_s = loss_s + per_block.sum()
            reg["season"] = w_season * loss_s
        if w_trend > 0 and self.dT:
            delta = F.softplus(self.trend_log_delta) * self.trend_scale
            reg["trend"] = w_trend * delta.pow(2).sum()
        return reg


# ============================================================
#          STR Koopman + Low-rank Residual (Hybrid)
# ============================================================
class STRKoopmanLayerLowRank(nn.Module):
    def __init__(
        self,
        dS: int,
        dT: int,
        dR: int,
        init_rho: float = 1.0,
        trend_scale: float = 1e-2,
        low_rank_r: int = 16,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.core = STRKoopmanLayer(
            dS=dS, dT=dT, dR=dR,
            init_rho=init_rho,
            trend_scale=trend_scale,
            device=device,
            dtype=dtype,
        )
        self.latent_dim = dS + dT + dR
        self.r = int(low_rank_r)

        if self.r > 0:
            self.U = nn.Parameter(torch.empty(self.latent_dim, self.r, device=device, dtype=dtype))
            self.V = nn.Parameter(torch.empty(self.latent_dim, self.r, device=device, dtype=dtype))
            nn.init.xavier_uniform_(self.U)
            nn.init.xavier_uniform_(self.V)
        else:
            self.register_buffer("U", torch.zeros(self.latent_dim, 0, device=device, dtype=dtype))
            self.register_buffer("V", torch.zeros(self.latent_dim, 0, device=device, dtype=dtype))

        self.alpha_logit = nn.Parameter(torch.tensor(0.0, device=device, dtype=dtype))

    def _alpha(self) -> torch.Tensor:
        return torch.sigmoid(self.alpha_logit)

    def forward_mul(self, z: torch.Tensor) -> torch.Tensor:
        base = self.core.forward_mul(z)
        if self.r == 0:
            return base
        alpha = self._alpha()
        vtz = z @ self.V
        residual = vtz @ self.U.T
        return base + alpha * residual

    def inverse_mul(self, y: torch.Tensor) -> torch.Tensor:
        return self.core.inverse_mul(y)

    def K(self) -> torch.Tensor:
        K_str = self.core.K()
        if self.r == 0:
            return K_str
        return K_str + self._alpha() * (self.U @ self.V.T)

    def losses(self, periods=None, w_season: float = 0.0, w_trend: float = 0.0, w_lr: float = 0.0):
        reg = self.core.losses(periods=periods, w_season=w_season, w_trend=w_trend)
        if w_lr > 0 and self.r > 0:
            reg["low_rank"] = w_lr * (self.U.pow(2).sum() + self.V.pow(2).sum())
        return reg


# ============================================================
#                         STR-AKAI (MLP aug)
# ============================================================
class STR_AKAI(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        n_layers_encoder: int = 3,
        augmentation_dims=(256, 128, 16),
        even_odd: bool = False,
        flow: str = "RNVP",
        device: str = "cpu",
        dS: int | None = None,
        dT: int | None = None,
        dR: int | None = None,
        init_rho: float = 1.0,
        trend_scale: float = 1e-2,
        low_rank_r: int = 16,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()

        self.input_dim = int(input_dim)
        self.augmentation_dim = int(augmentation_dims[-1])
        self.latent_dim = self.input_dim + self.augmentation_dim
        self.device = device
        self.dtype = dtype

        if dS is None or dT is None:
            dS_auto = 2 * ((self.latent_dim // 4) // 2)
            dT_auto = max(2, self.latent_dim // 8)
            if dS is None:
                dS = max(4, dS_auto)
            if dT is None:
                dT = dT_auto

        if dR is None:
            dR = self.latent_dim - (int(dS) + int(dT))

        self.dS, self.dT, self.dR = int(dS), int(dT), int(dR)
        assert self.dS % 2 == 0, "dS must be even."
        assert self.dS + self.dT + self.dR == self.latent_dim

        base_mu = torch.zeros(self.latent_dim, device=device, dtype=dtype)
        base_cov = torch.eye(self.latent_dim, device=device, dtype=dtype)
        base_dist = MultivariateNormal(base_mu, base_cov)

        flow_u = flow.upper()
        if flow_u == "RNVP":
            self.invertible_encoder = stacked_NVP(
                self.input_dim,
                self.input_dim // 2,
                hidden=hidden_dim,
                n=n_layers_encoder,
                base_dist=base_dist,
                even_odd=even_odd,
            ).to(device)
        elif flow_u == "NICE":
            self.invertible_encoder = stacked_NICE(
                self.input_dim,
                self.input_dim // 2,
                hidden=hidden_dim,
                n=n_layers_encoder,
                base_dist=base_dist,
                even_odd=even_odd,
            ).to(device)
        else:
            raise ValueError('Argument "flow" should be "NICE" or "RNVP".')

        self.augmentation_encoder = nn.ModuleList()
        self.augmentation_encoder.add_module("encoder_1", nn.Linear(self.input_dim, augmentation_dims[0]))
        for i in range(len(augmentation_dims) - 2):
            self.augmentation_encoder.add_module(
                f"encoder_{i+2}",
                nn.Linear(augmentation_dims[i], augmentation_dims[i + 1]),
            )
        self.augmentation_encoder.add_module(
            f"encoder_{len(augmentation_dims)}",
            nn.Linear(augmentation_dims[-2], self.augmentation_dim),
        )

        self.K_layer = STRKoopmanLayerLowRank(
            dS=self.dS,
            dT=self.dT,
            dR=self.dR,
            init_rho=init_rho,
            trend_scale=trend_scale,
            low_rank_r=low_rank_r,
            device=device,
            dtype=dtype,
        ).to(device)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z_inv, _ = self.invertible_encoder(x)
        z_aug = x
        for li, layer in enumerate(self.augmentation_encoder):
            z_aug = layer(z_aug)
            if li < len(self.augmentation_encoder) - 1:
                z_aug = F.relu(z_aug)
        return torch.cat([z_inv, z_aug], dim=-1)

    def log_jacob(self, x: torch.Tensor) -> torch.Tensor:
        _, lj = self.invertible_encoder(x)
        return lj

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.invertible_encoder.inverse(z[:, : self.input_dim])

    def one_step_ahead(self, z: torch.Tensor) -> torch.Tensor:
        return self.K_layer.forward_mul(z)

    def one_step_back(self, z: torch.Tensor) -> torch.Tensor:
        return self.K_layer.inverse_mul(z)

    def forward(self, x: torch.Tensor):
        phi = self.encode(x)
        phi_next = self.one_step_ahead(phi)
        x_next = self.decode(phi_next)
        return x_next, phi, phi_next

    def forward_n(self, x: torch.Tensor, n: int):
        phi = self.encode(x)
        for _ in range(int(n)):
            phi = self.one_step_ahead(phi)
        return self.decode(phi)

    def forward_n_remember(self, x: torch.Tensor, n: int, training: bool = False, center: bool = False):
        phi0 = self.encode(x)
        B, d = phi0.shape
        phis = phi0.new_empty((int(n) + 1, B, d))
        phis[0] = phi0
        for t in range(int(n)):
            phis[t + 1] = self.one_step_ahead(phis[t])
        x_advanced = None if training else self.decode(phis[-1])
        return x_advanced, phis

    def forward_n_multiple(self, *args, **kwargs):
        raise NotImplementedError("forward_n_multiple requires a stochastic encoder; not implemented here.")

    def koopman_regularizers(self, periods=None, w_season: float = 0.0, w_trend: float = 0.0, w_lr: float = 0.0):
        return self.K_layer.losses(periods=periods, w_season=w_season, w_trend=w_trend, w_lr=w_lr)

    def configure_optimizers(self, lr: float = 1e-3, K_lr: float | None = None, weight_decay: float = 0.0):
        if K_lr is None:
            K_lr = lr
        groups = [
            {"params": [p for n, p in self.named_parameters() if not n.startswith("K_layer.")], "lr": lr, "weight_decay": weight_decay},
            {"params": list(self.K_layer.parameters()), "lr": K_lr, "weight_decay": 0.0},
        ]
        return torch.optim.Adam(groups)


# ============================================================
#             (Optional) RFF augmentation variant
# ============================================================
class RFFAugmentLearnable(nn.Module):
    def __init__(
        self,
        in_features: int,
        m: int = 256,
        sigma: float = 0.5,
        train_affine: bool = True,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.m = int(m)

        W = sigma * torch.randn(self.in_features, self.m, device=device, dtype=dtype)
        b = 2 * math.pi * torch.rand(self.m, device=device, dtype=dtype)
        self.register_buffer("W", W)
        self.register_buffer("b", b)

        self.s = nn.Parameter(torch.ones(self.m, device=device, dtype=dtype))

        if train_affine:
            self.gamma = nn.Parameter(torch.ones(2 * self.m, device=device, dtype=dtype))
            self.beta = nn.Parameter(torch.zeros(2 * self.m, device=device, dtype=dtype))
        else:
            self.register_buffer("gamma", torch.ones(2 * self.m, device=device, dtype=dtype))
            self.register_buffer("beta", torch.zeros(2 * self.m, device=device, dtype=dtype))

    @property
    def out_features(self):
        return 2 * self.m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = (x @ self.W) * self.s + self.b
        z = torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)
        return z * self.gamma + self.beta


class STR_AKAI_RFF(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        n_layers_encoder: int = 3,
        rff_m: int = 64,
        rff_sigma: float = 0.5,
        rff_train_affine: bool = True,
        even_odd: bool = False,
        flow: str = "NICE",
        device: str = "cpu",
        dS: int | None = None,
        dT: int | None = None,
        dR: int | None = None,
        init_rho: float = 1.0,
        trend_scale: float = 1e-2,
        low_rank_r: int = 16,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.input_dim = int(input_dim)

        self.rff = RFFAugmentLearnable(
            in_features=self.input_dim,
            m=int(rff_m),
            sigma=float(rff_sigma),
            train_affine=rff_train_affine,
            device=device,
            dtype=dtype,
        )
        self.aug_norm = nn.LayerNorm(self.rff.out_features)
        self.augmentation_dim = self.rff.out_features
        self.latent_dim = self.input_dim + self.augmentation_dim

        if dS is None or dT is None:
            dS_auto = 2 * ((self.latent_dim // 4) // 2)
            dT_auto = max(2, self.latent_dim // 8)
            if dS is None:
                dS = max(4, dS_auto)
            if dT is None:
                dT = dT_auto

        if dR is None:
            dR = self.latent_dim - (int(dS) + int(dT))

        self.dS, self.dT, self.dR = int(dS), int(dT), int(dR)
        assert self.dS % 2 == 0
        assert self.dS + self.dT + self.dR == self.latent_dim

        base_mu = torch.zeros(self.latent_dim, device=device, dtype=dtype)
        base_cov = torch.eye(self.latent_dim, device=device, dtype=dtype)
        base_dist = MultivariateNormal(base_mu, base_cov)

        flow_u = flow.upper()
        if flow_u == "RNVP":
            self.invertible_encoder = stacked_NVP(
                self.input_dim,
                self.input_dim // 2,
                hidden=hidden_dim,
                n=n_layers_encoder,
                base_dist=base_dist,
                even_odd=even_odd,
            ).to(device)
        elif flow_u == "NICE":
            self.invertible_encoder = stacked_NICE(
                self.input_dim,
                self.input_dim // 2,
                hidden=hidden_dim,
                n=n_layers_encoder,
                base_dist=base_dist,
                even_odd=even_odd,
            ).to(device)
        else:
            raise ValueError('Argument "flow" should be "NICE" or "RNVP".')

        self.K_layer = STRKoopmanLayerLowRank(
            dS=self.dS,
            dT=self.dT,
            dR=self.dR,
            init_rho=init_rho,
            trend_scale=trend_scale,
            low_rank_r=low_rank_r,
            device=device,
            dtype=dtype,
        ).to(device)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z_inv, _ = self.invertible_encoder(x)
        z_aug = self.aug_norm(self.rff(x))
        return torch.cat([z_inv, z_aug], dim=-1)

    def log_jacob(self, x: torch.Tensor) -> torch.Tensor:
        _, lj = self.invertible_encoder(x)
        return lj

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.invertible_encoder.inverse(z[:, : self.input_dim])

    def one_step_ahead(self, z: torch.Tensor) -> torch.Tensor:
        return self.K_layer.forward_mul(z)

    def one_step_back(self, z: torch.Tensor) -> torch.Tensor:
        return self.K_layer.inverse_mul(z)

    def forward(self, x: torch.Tensor):
        phi = self.encode(x)
        phi_next = self.one_step_ahead(phi)
        x_next = self.decode(phi_next)
        return x_next, phi, phi_next

    def forward_n(self, x: torch.Tensor, n: int):
        phi = self.encode(x)
        for _ in range(int(n)):
            phi = self.one_step_ahead(phi)
        return self.decode(phi)

    def forward_n_remember(self, x: torch.Tensor, n: int, training: bool = False, center: bool = False):
        phi0 = self.encode(x)
        B, d = phi0.shape
        phis = phi0.new_empty((int(n) + 1, B, d))
        phis[0] = phi0
        for t in range(int(n)):
            phis[t + 1] = self.one_step_ahead(phis[t])
        x_advanced = None if training else self.decode(phis[-1])
        return x_advanced, phis

    def koopman_regularizers(self, periods=None, w_season: float = 0.0, w_trend: float = 0.0, w_lr: float = 0.0):
        return self.K_layer.losses(periods=periods, w_season=w_season, w_trend=w_trend, w_lr=w_lr)

    def configure_optimizers(self, lr: float = 1e-3, K_lr: float | None = None, weight_decay: float = 0.0):
        if K_lr is None:
            K_lr = lr * 0.5
        groups = [
            {"params": [p for n, p in self.named_parameters() if not n.startswith("K_layer.")], "lr": lr, "weight_decay": weight_decay},
            {"params": list(self.K_layer.parameters()), "lr": K_lr, "weight_decay": 0.0},
        ]
        return torch.optim.Adam(groups)
