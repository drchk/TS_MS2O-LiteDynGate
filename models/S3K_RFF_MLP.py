# AIKAE/models/S3K_RFF_MLP.py
# ------------------------------------------------------------
# S3K_RFF_MLP: Non-invertible Structured Seasonal-Trend-Residual Koopman
#              with RFF residual lift + low-rank residual + MLP decoder.
#
# Key points:
#  - NO invertible flow (no NICE/RealNVP). Encoder+decoder are standard MLPs.
#  - Seasonal part uses 2x2 rotation blocks with harmonic init via init_period.
#  - Residual lift uses learnable RFF (cos/sin) features from x.
#  - Koopman step: STR core + optional gated low-rank residual.
# ------------------------------------------------------------

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, List, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
#                 Learnable RFF Lift
# ============================================================
class RFFAugmentLearnable(nn.Module):
    """
    Random Fourier Features (learnable scale + optional affine).
    Output: [cos(xW*s + b), sin(xW*s + b)]  -> 2m dims
    """
    def __init__(
        self,
        in_features: int,
        m: int = 96,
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

        # per-feature scale
        self.s = nn.Parameter(torch.ones(self.m, device=device, dtype=dtype))

        if train_affine:
            self.gamma = nn.Parameter(torch.ones(2 * self.m, device=device, dtype=dtype))
            self.beta = nn.Parameter(torch.zeros(2 * self.m, device=device, dtype=dtype))
        else:
            self.register_buffer("gamma", torch.ones(2 * self.m, device=device, dtype=dtype))
            self.register_buffer("beta", torch.zeros(2 * self.m, device=device, dtype=dtype))

    @property
    def out_features(self) -> int:
        return 2 * self.m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = (x @ self.W) * self.s + self.b
        z = torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)
        return z * self.gamma + self.beta


# ============================================================
#                   Optional state gate
# ============================================================
class AlphaGate(nn.Module):
    """
    α(z) either scalar (global) or state-dependent.
    Returns shape (B,1).
    """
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


# ============================================================
#              Structured STR Koopman core
# ============================================================
class STRKoopmanCore(nn.Module):
    """
    z = [zS, zT, zR]
      zS: seasonal (pairs of 2D oscillators)
      zT: trend (diagonal growth 1+delta)
      zR: residual (diagonal tanh)

    Seasonal init: theta_i ~ 2π k / init_period
    """
    def __init__(
        self,
        dS: int,
        dT: int,
        dR: int,
        init_rho: float = 1.0,
        trend_scale: float = 1e-2,
        init_period: Optional[int] = 96,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
        bound_rho: bool = False,
        rho_max: float = 1.05,
    ):
        super().__init__()
        assert dS % 2 == 0, "dS must be even."
        self.dS, self.dT, self.dR = int(dS), int(dT), int(dR)
        self.m = self.dS // 2
        self.trend_scale = float(trend_scale)
        self.bound_rho = bool(bound_rho)
        self.rho_max = float(rho_max)

        # theta init on harmonic grid if init_period provided
        if self.m > 0:
            if init_period is None:
                theta0 = torch.zeros(self.m, device=device, dtype=dtype)
            else:
                ks = torch.arange(1, self.m + 1, device=device, dtype=dtype)
                theta0 = 2.0 * math.pi * ks / float(init_period)
            self.theta = nn.Parameter(theta0)
        else:
            self.register_buffer("theta", torch.zeros(0, device=device, dtype=dtype))

        # rho parameterization
        if self.m > 0:
            if self.bound_rho:
                # rho = rho_max * sigmoid(logit)
                rho0 = torch.full((self.m,), float(init_rho), device=device, dtype=dtype)
                rho0 = rho0.clamp(1e-4, self.rho_max - 1e-4)
                self.rho_logit = nn.Parameter(torch.logit(rho0 / self.rho_max))
            else:
                self.rho = nn.Parameter(torch.full((self.m,), float(init_rho), device=device, dtype=dtype))
        else:
            if self.bound_rho:
                self.register_buffer("rho_logit", torch.zeros(0, device=device, dtype=dtype))
            else:
                self.register_buffer("rho", torch.zeros(0, device=device, dtype=dtype))

        # trend diagonal (1 + softplus(log_delta)*trend_scale)
        if self.dT > 0:
            self.trend_log_delta = nn.Parameter(torch.full((self.dT,), -4.0, device=device, dtype=dtype))
        else:
            self.register_buffer("trend_log_delta", torch.zeros(0, device=device, dtype=dtype))

        # residual diagonal tanh
        if self.dR > 0:
            self.resid_logit = nn.Parameter(torch.zeros(self.dR, device=device, dtype=dtype))
        else:
            self.register_buffer("resid_logit", torch.zeros(0, device=device, dtype=dtype))

    def _rho(self) -> torch.Tensor:
        if self.m == 0:
            return self.theta.new_zeros((0,))
        if self.bound_rho:
            return self.rho_max * torch.sigmoid(self.rho_logit)
        return self.rho

    def forward_mul(self, z: torch.Tensor) -> torch.Tensor:
        B = z.size(0)
        dS, dT, dR = self.dS, self.dT, self.dR

        zS = z[:, :dS] if dS else z.new_zeros((B, 0))
        zT = z[:, dS:dS + dT] if dT else z.new_zeros((B, 0))
        zR = z[:, dS + dT:dS + dT + dR] if dR else z.new_zeros((B, 0))

        # seasonal
        if dS:
            m = self.m
            zS2 = zS.view(B, m, 2)
            x, y = zS2[..., 0], zS2[..., 1]

            c = torch.cos(self.theta).view(1, m)
            s = torch.sin(self.theta).view(1, m)
            rho = self._rho().view(1, m)

            x_new = rho * (c * x - s * y)
            y_new = rho * (s * x + c * y)
            outS = torch.stack([x_new, y_new], dim=-1).view(B, dS)
        else:
            outS = zS

        # trend
        if dT:
            delta = F.softplus(self.trend_log_delta) * self.trend_scale
            outT = zT * (1.0 + delta)
        else:
            outT = zT

        # residual diag
        if dR:
            outR = zR * torch.tanh(self.resid_logit)
        else:
            outR = zR

        return torch.cat([outS, outT, outR], dim=-1)

    def losses(
        self,
        periods: Optional[List[int]] = None,
        w_season: float = 0.0,
        w_trend: float = 0.0,
        w_rho: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        reg: Dict[str, torch.Tensor] = {}

        # seasonal periodicity regularizer (encourage K^P ~ I on seasonal block)
        if w_season > 0 and self.dS and periods:
            rho = self._rho().clamp_min(1e-6)
            theta = self.theta
            loss_s = torch.zeros((), device=theta.device, dtype=theta.dtype)
            for P in periods:
                P = int(P)
                rhoP = rho.pow(P)
                cosPt = torch.cos(theta * P)
                per_block = 2.0 * (rhoP ** 2) + 2.0 - 4.0 * rhoP * cosPt
                loss_s = loss_s + per_block.sum()
            reg["season"] = w_season * loss_s

        if w_trend > 0 and self.dT:
            delta = F.softplus(self.trend_log_delta) * self.trend_scale
            reg["trend"] = w_trend * delta.pow(2).sum()

        # optional: keep rho near 1 (or below 1)
        if w_rho > 0 and self.m:
            rho = self._rho()
            reg["rho"] = w_rho * (rho.clamp_min(0.0) - 1.0).pow(2).sum()

        return reg


class STRKoopmanLowRank(nn.Module):
    """
    z_next = STR_core(z) + α(z) * ( (z @ V) @ U^T )
    Optionally use identity-mix for stability:
      z_next = (1-α) * STR_core(z) + α * (STR_core(z) + lowrank(z)) = STR_core(z) + α*lowrank(z)
    (kept explicit for clarity; same formula)
    """
    def __init__(
        self,
        dS: int,
        dT: int,
        dR: int,
        low_rank_r: int = 16,
        gate_mode: str = "scalar",   # "scalar" or "state"
        init_rho: float = 1.0,
        trend_scale: float = 1e-2,
        init_period: Optional[int] = 96,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
        bound_rho: bool = False,
        rho_max: float = 1.05,
    ):
        super().__init__()
        self.core = STRKoopmanCore(
            dS=dS, dT=dT, dR=dR,
            init_rho=init_rho,
            trend_scale=trend_scale,
            init_period=init_period,
            device=device,
            dtype=dtype,
            bound_rho=bound_rho,
            rho_max=rho_max,
        )
        self.latent_dim = int(dS + dT + dR)
        self.r = int(low_rank_r)

        if self.r > 0:
            self.U = nn.Parameter(torch.empty(self.latent_dim, self.r, device=device, dtype=dtype))
            self.V = nn.Parameter(torch.empty(self.latent_dim, self.r, device=device, dtype=dtype))
            nn.init.xavier_uniform_(self.U)
            nn.init.xavier_uniform_(self.V)
        else:
            self.register_buffer("U", torch.zeros(self.latent_dim, 0, device=device, dtype=dtype))
            self.register_buffer("V", torch.zeros(self.latent_dim, 0, device=device, dtype=dtype))

        self.gate = AlphaGate(self.latent_dim, mode=gate_mode)

    def forward_mul(self, z: torch.Tensor) -> torch.Tensor:
        base = self.core.forward_mul(z)
        if self.r == 0:
            return base
        alpha = self.gate(z)  # (B,1)
        lr = (z @ self.V) @ self.U.T  # (B,d)
        return base + alpha * lr

    def losses(
        self,
        periods: Optional[List[int]] = None,
        w_season: float = 0.0,
        w_trend: float = 0.0,
        w_lr: float = 0.0,
        w_rho: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        reg = self.core.losses(periods=periods, w_season=w_season, w_trend=w_trend, w_rho=w_rho)
        if w_lr > 0 and self.r > 0:
            reg["low_rank"] = w_lr * (self.U.pow(2).sum() + self.V.pow(2).sum())
        return reg


# ============================================================
#                  Main model (non-invertible)
# ============================================================
class S3K_RFF_MLP(nn.Module):
    """
    Non-invertible:
      z = Enc(x) where z = [zS,zT,zR]
      z_next = K(z)
      x_next = Dec(z_next)

    Encoder includes RFF lift feeding residual slice zR.
    Decoder is an MLP.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        latent_dim: Optional[int] = None,   # if None -> auto from dS,dT,dR
        dS: Optional[int] = None,
        dT: Optional[int] = None,
        dR: Optional[int] = None,
        rff_m: int = 96,
        rff_sigma: float = 0.5,
        rff_train_affine: bool = True,
        init_period: Optional[int] = 96,
        init_rho: float = 1.0,
        trend_scale: float = 1e-2,
        low_rank_r: int = 16,
        gate_mode: str = "state",  # "scalar" or "state"
        use_skip: bool = False,    # optional one-step skip: x_next += x (only in forward())
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
        bound_rho: bool = False,
        rho_max: float = 1.05,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.use_skip = bool(use_skip)

        # choose latent dims
        if latent_dim is None:
            # default: slightly overcomplete but not huge
            # (keeps S/T interpretable while giving R some room)
            latent_dim = max(64, min(4 * self.input_dim, 256))
        latent_dim = int(latent_dim)

        if dS is None or dT is None or dR is None:
            # reasonable auto split
            dS_auto = 2 * ((latent_dim // 4) // 2)   # ~ 1/4 as seasonal pairs
            dT_auto = max(8, latent_dim // 8)
            dS = dS_auto if dS is None else int(dS)
            dT = dT_auto if dT is None else int(dT)
            dR = latent_dim - dS - dT if dR is None else int(dR)

        self.dS, self.dT, self.dR = int(dS), int(dT), int(dR)
        assert self.dS % 2 == 0, "dS must be even."
        assert self.dS + self.dT + self.dR == latent_dim, "dS+dT+dR must equal latent_dim."
        self.latent_dim = latent_dim

        # RFF lift to help residual slice
        self.rff = RFFAugmentLearnable(
            in_features=self.input_dim,
            m=int(rff_m),
            sigma=float(rff_sigma),
            train_affine=bool(rff_train_affine),
            device=device,
            dtype=dtype,
        )
        self.rff_norm = nn.LayerNorm(self.rff.out_features)

        # Encoder:
        #  - base MLP produces a shared hidden
        #  - heads produce zS, zT
        #  - residual head consumes [hidden ; RFF(x)] -> zR
        self.enc_base = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
        )

        self.enc_S = nn.Linear(self.hidden_dim, self.dS) if self.dS else None
        self.enc_T = nn.Linear(self.hidden_dim, self.dT) if self.dT else None

        self.enc_R = nn.Sequential(
            nn.Linear(self.hidden_dim + self.rff.out_features, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.dR) if self.dR else nn.Identity(),
        )

        self.z_norm = nn.LayerNorm(self.latent_dim)

        # Koopman layer
        self.K_layer = STRKoopmanLowRank(
            dS=self.dS,
            dT=self.dT,
            dR=self.dR,
            low_rank_r=low_rank_r,
            gate_mode=gate_mode,
            init_rho=init_rho,
            trend_scale=trend_scale,
            init_period=init_period,
            device=device,
            dtype=dtype,
            bound_rho=bound_rho,
            rho_max=rho_max,
        )

        # Decoder (MLP)
        self.dec = nn.Sequential(
            nn.Linear(self.latent_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.input_dim),
        )

        # small init on last layer can help stability
        nn.init.zeros_(self.dec[-1].bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.enc_base(x)
        z_parts = []

        if self.dS:
            zS = self.enc_S(h)
            z_parts.append(zS)
        if self.dT:
            zT = self.enc_T(h)
            z_parts.append(zT)

        if self.dR:
            rff = self.rff_norm(self.rff(x))
            zR = self.enc_R(torch.cat([h, rff], dim=-1))
            z_parts.append(zR)

        z = torch.cat(z_parts, dim=-1) if len(z_parts) > 1 else z_parts[0]
        return self.z_norm(z)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec(z)

    def one_step_ahead(self, z: torch.Tensor) -> torch.Tensor:
        return self.K_layer.forward_mul(z)

    def forward(self, x: torch.Tensor):
        z = self.encode(x)
        z_next = self.one_step_ahead(z)
        x_next = self.decode(z_next)
        if self.use_skip:
            x_next = x_next + x
        return x_next, z, z_next

    @torch.no_grad()
    def forward_n(self, x: torch.Tensor, n: int) -> torch.Tensor:
        z = self.encode(x)
        for _ in range(int(n)):
            z = self.one_step_ahead(z)
        return self.decode(z)

    def forward_n_remember(self, x: torch.Tensor, n: int, training: bool = False):
        z0 = self.encode(x)
        B, d = z0.shape
        zs = z0.new_empty((int(n) + 1, B, d))
        zs[0] = z0
        for t in range(int(n)):
            zs[t + 1] = self.one_step_ahead(zs[t])
        x_out = None if training else self.decode(zs[-1])
        return x_out, zs

    def latent_rollout(
        self,
        z0: torch.Tensor,
        steps: int,
        teacher_latents: Optional[torch.Tensor] = None,  # (B,steps,d)
        teacher_forcing_prob: float = 0.0,
    ) -> torch.Tensor:
        """
        Returns latents (B,steps,d).
        Matches your existing training loop expectations.
        """
        z_curr = z0
        zs = []

        use_tf = (teacher_latents is not None) and (teacher_forcing_prob > 0.0) and self.training

        for t in range(int(steps)):
            z_next_model = self.one_step_ahead(z_curr)

            if use_tf:
                z_teacher_t = teacher_latents[:, t, :]
                if teacher_forcing_prob >= 1.0:
                    z_next = z_teacher_t
                else:
                    mask = (torch.rand(z_next_model.shape[0], 1, device=z_next_model.device) < teacher_forcing_prob).float()
                    z_next = mask * z_teacher_t + (1.0 - mask) * z_next_model
            else:
                z_next = z_next_model

            zs.append(z_next)
            z_curr = z_next

        return torch.stack(zs, dim=1)

    def koopman_regularizers(
        self,
        periods: Optional[List[int]] = None,
        w_season: float = 0.0,
        w_trend: float = 0.0,
        w_lr: float = 0.0,
        w_rho: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        return self.K_layer.losses(
            periods=periods,
            w_season=w_season,
            w_trend=w_trend,
            w_lr=w_lr,
            w_rho=w_rho,
        )

    def configure_optimizers(self, lr: float = 1e-3, K_lr: Optional[float] = None, weight_decay: float = 0.0):
        if K_lr is None:
            K_lr = lr
        groups = [
            {"params": [p for n, p in self.named_parameters() if not n.startswith("K_layer.")], "lr": lr, "weight_decay": weight_decay},
            {"params": list(self.K_layer.parameters()), "lr": K_lr, "weight_decay": 0.0},
        ]
        return torch.optim.Adam(groups)


# ============================================================
#                         Quick test
# ============================================================
if __name__ == "__main__":
    torch.manual_seed(0)
    B = 16
    seq_len = 192
    x = torch.randn(B, seq_len)

    model = S3K_RFF_MLP(
        input_dim=seq_len,
        hidden_dim=256,
        latent_dim=256,
        rff_m=96,
        init_period=96,
        low_rank_r=16,
        gate_mode="state",
        use_skip=False,
    )
    y, z, z1 = model(x)
    print("y:", y.shape, "z:", z.shape, "z1:", z1.shape)

    # save / load smoke test
    path = "s3k_rff_mlp.pt"
    torch.save(model.state_dict(), path)
    m2 = S3K_RFF_MLP(input_dim=seq_len, hidden_dim=256, latent_dim=256, rff_m=96, init_period=96, low_rank_r=16, gate_mode="state")
    m2.load_state_dict(torch.load(path, map_location="cpu"))
    y2, _, _ = m2(x)
    print("reload ok, mae:", (y - y2).abs().mean().item())
