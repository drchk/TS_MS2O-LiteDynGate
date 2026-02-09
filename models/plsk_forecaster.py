# plsk_forecaster.py
# ------------------------------------------------------------
# Phase-Locked Structured Koopman Forecaster (PLSK-Forecaster)
# ------------------------------------------------------------
# Key upgrade (publishable/theoretical):
#   ✅ Seasonal rotation states initialized by Fourier projection from x
#      (Koopman eigenfunctions for rotations are Fourier modes).
#   ✅ Multiple harmonics per period (Fourier series), so seasonality is not limited
#      to a single sinusoid per period (baseline repeat is non-sinusoidal).
#   ✅ Optional "hybrid" mode: Fourier init + small learned correction.
#
# Decomposition:
#   ŷ = y_trend (anchored Jordan) + y_season (phase-locked Fourier rotations + bank) + y_res (stable residual)
# ------------------------------------------------------------

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------
# RevIN (standard in LTSF)
# -------------------------
class RevIN(nn.Module):
    """Reversible Instance Normalization (per-sample, per-channel)."""
    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.gamma = nn.Parameter(torch.ones(1, 1, num_features))
            self.beta = nn.Parameter(torch.zeros(1, 1, num_features))
        else:
            self.register_parameter("gamma", None)
            self.register_parameter("beta", None)
        self._cached_mean = None
        self._cached_std = None

    def norm(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True, unbiased=False).clamp(min=self.eps)
        self._cached_mean = mean
        self._cached_std = std
        x = (x - mean) / std
        if self.affine:
            x = x * self.gamma + self.beta
        return x

    def denorm(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, H, C)
        if self.affine:
            x = (x - self.beta) / (self.gamma.clamp(min=self.eps))
        mean = self._cached_mean
        std = self._cached_std
        if mean is None or std is None:
            raise RuntimeError("RevIN.denorm called before norm.")
        return x * std + mean


# ------------------------------------------------------------
# Helpers: known periods by dataset (step-based, LTSF standard)
# ------------------------------------------------------------
def default_periods_for_dataset(dataset: str) -> List[int]:
    dataset = (dataset or "").strip()
    if dataset in ["ETTh1", "ETTh2", "ECL", "Traffic"]:
        return [24, 168]
    if dataset in ["ETTm1", "ETTm2"]:
        return [96, 672]
    if dataset == "Weather":
        return [144, 1008]
    if dataset == "ILI":
        return [52]
    return [24, 168]


# ------------------------------------------------------------
# Trend rollouts (Jordan blocks)
# ------------------------------------------------------------
def jordan_trend_rollout(level: torch.Tensor, slope: torch.Tensor, steps: int) -> torch.Tensor:
    k = torch.arange(1, steps + 1, device=level.device, dtype=level.dtype).view(1, steps, 1)
    return level.unsqueeze(1) + k * slope.unsqueeze(1)

def jordan_trend_rollout_degree2(level: torch.Tensor, slope: torch.Tensor, accel: torch.Tensor, steps: int) -> torch.Tensor:
    k = torch.arange(1, steps + 1, device=level.device, dtype=level.dtype).view(1, steps, 1)
    quad = (k * (k - 1) / 2.0)
    return level.unsqueeze(1) + k * slope.unsqueeze(1) + quad * accel.unsqueeze(1)


# ------------------------------------------------------------
# Sparsemax (true sparse simplex projection)
# ------------------------------------------------------------
def sparsemax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Sparsemax: Martins & Astudillo (2016)."""
    z = logits
    z_sorted, _ = torch.sort(z, dim=dim, descending=True)
    z_cumsum = z_sorted.cumsum(dim)

    r = torch.arange(1, z.size(dim) + 1, device=z.device, dtype=z.dtype)
    view = [1] * z.dim()
    view[dim] = -1
    r = r.view(view)

    support = 1 + r * z_sorted > z_cumsum
    k = support.sum(dim=dim, keepdim=True).clamp(min=1)

    z_cumsum_k = z_cumsum.gather(dim, k - 1)
    tau = (z_cumsum_k - 1) / k
    return torch.clamp(z - tau, min=0)


# ------------------------------------------------------------
# 2-parameter exponential attention pooling (learnable EMA-like)
# ------------------------------------------------------------
class ExpAttnPool(nn.Module):
    """
    Ultra-cheap temporal attention:
      w_t ∝ exp(beta * t), normalized over t.
    plus a learnable mix with last value:
      context = alpha * x_last + (1-alpha) * sum_t w_t x_t
    """
    def __init__(self, init_beta: float = 0.0, init_alpha: float = 0.5):
        super().__init__()
        self.beta = nn.Parameter(torch.tensor(float(init_beta)))
        init_alpha = float(torch.tensor(init_alpha).clamp(1e-4, 1 - 1e-4))
        self.logit_alpha = nn.Parameter(torch.logit(torch.tensor(init_alpha)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, C = x.shape
        # time index centered at last: t in [-(L-1), ..., 0]
        t = torch.arange(L, device=x.device, dtype=x.dtype) - (L - 1)
        logits = self.beta * t
        w = torch.softmax(logits, dim=0).view(1, L, 1)
        ema = (w * x).sum(dim=1)
        x_last = x[:, -1, :]
        alpha = torch.sigmoid(self.logit_alpha)
        return alpha * x_last + (1 - alpha) * ema


# ------------------------------------------------------------
# Seasonal rotations (vectorized)
# ------------------------------------------------------------
def rotation_rollout(z0: torch.Tensor, omegas: torch.Tensor, steps: int) -> torch.Tensor:
    """
    z0:     (B, C, K, 2)
    omegas: (K,)
    returns: (B, steps, C, K, 2)
    """
    B, C, K, _ = z0.shape
    k = torch.arange(1, steps + 1, device=z0.device, dtype=z0.dtype).view(1, steps, 1, 1)
    omega = omegas.view(1, 1, 1, K)
    ang = k * omega
    cos = torch.cos(ang)
    sin = torch.sin(ang)

    x = z0[..., 0].unsqueeze(1)  # (B,1,C,K)
    y = z0[..., 1].unsqueeze(1)

    x_new = cos * x - sin * y
    y_new = sin * x + cos * y
    return torch.stack([x_new, y_new], dim=-1)  # (B,H,C,K,2)


# ------------------------------------------------------------
# Stable residual operator (contractive by construction)
# ------------------------------------------------------------
class ContractiveLowRankResidual(nn.Module):
    """
    z_next = rho * Q z, with Q orthogonal via Cayley transform of skew-symmetric A.
    """
    def __init__(self, d_res: int, rank: int = 8, rho: float = 0.99):
        super().__init__()
        self.d = d_res
        self.r = rank
        self.rho_param = nn.Parameter(torch.tensor(float(rho)).logit())
        self.U = nn.Parameter(torch.randn(d_res, rank) / math.sqrt(d_res))
        self.V = nn.Parameter(torch.randn(d_res, rank) / math.sqrt(d_res))

    def rho(self) -> torch.Tensor:
        return torch.sigmoid(self.rho_param).clamp(0.0, 0.9995)

    def _A(self) -> torch.Tensor:
        return self.U @ self.V.T - self.V @ self.U.T

    def compute_Q(self, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        A = self._A().to(device=device, dtype=dtype)
        I = torch.eye(self.d, device=device, dtype=dtype)
        return torch.linalg.solve(I - A, I + A)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        Q = self.compute_Q(z.dtype, z.device)
        M = self.rho() * Q
        return z @ M.T


# ------------------------------------------------------------
# Config
# ------------------------------------------------------------
@dataclass
class PLSKConfig:
    seq_len: int = 96
    pred_len: int = 336
    d_model: int = 256

    # residual latent + operator
    d_res: int = 128
    res_rank: int = 8

    # trend
    trend_degree: int = 1  # 1 or 2

    # trend correction scales
    trend_level_scale: float = 0.10
    trend_slope_scale: float = 0.01
    trend_accel_scale: float = 0.001  # only used for degree-2

    # normalization
    use_revin: bool = True

    # dataset periods
    periods: Optional[List[int]] = None
    dataset_name: Optional[str] = None

    # encoder mode (for trend/res; season init no longer depends on this)
    encoder_mode: str = "exp_attn"  # "exp_attn" or "flatten"
    exp_attn_init_beta: float = 0.0
    exp_attn_init_alpha: float = 0.5

    # frequency bank
    bank_eps: float = 0.01
    bank_multipliers: Tuple[int, ...] = (-1, 0, 1)
    bank_sparse: bool = True

    # ✅ season representation capacity
    season_harmonics: int = 8  # number of Fourier harmonics per period
    season_init: str = "hybrid"  # "fourier" | "learned" | "hybrid"
    season_corr_scale: float = 0.10  # only for hybrid

    # optional: per-sample bank adjustment (small, stable)
    bank_conditional: bool = True
    bank_cond_scale: float = 0.5


# ------------------------------------------------------------
# Model
# ------------------------------------------------------------
class PLSKForecaster(nn.Module):
    """
    PLSK-Forecaster with:
      - Trend Jordan rollout (anchored baseline + small learned correction)
      - Seasonal phase-locked oscillator bank initialized by Fourier projection + harmonics
      - Contractive residual Koopman operator (Cayley orthogonal * rho)
      - Cheap exp attention pooling encoder OR flattened window encoder (for trend/res)
    """
    def __init__(self, n_features: int, cfg: PLSKConfig):
        super().__init__()
        self.C = n_features
        self.cfg = cfg

        if cfg.periods is None:
            periods = default_periods_for_dataset(cfg.dataset_name) if cfg.dataset_name else [24, 168]
        else:
            periods = list(cfg.periods)
        self.periods = periods
        self.n_periods = len(periods)

        self.bank_multipliers = torch.tensor(cfg.bank_multipliers, dtype=torch.float32)
        self.bank_size = len(cfg.bank_multipliers)

        if cfg.season_harmonics <= 0:
            raise ValueError("season_harmonics must be >= 1")
        self.HM = int(cfg.season_harmonics)

        self.revin = RevIN(n_features) if cfg.use_revin else None

        # --- Encoder input (trend/res only)
        self.exp_pool = None
        if cfg.encoder_mode.lower() == "exp_attn":
            self.exp_pool = ExpAttnPool(cfg.exp_attn_init_beta, cfg.exp_attn_init_alpha)
            enc_in = 2 * n_features
        elif cfg.encoder_mode.lower() == "flatten":
            enc_in = cfg.seq_len * n_features
        else:
            raise ValueError("encoder_mode must be 'exp_attn' or 'flatten'")

        self.enc = nn.Sequential(
            nn.Linear(enc_in, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
        )

        # trend head (zero-init to avoid init blow-up)
        if cfg.trend_degree == 1:
            self.trend_head = nn.Linear(cfg.d_model, 2 * n_features)
        elif cfg.trend_degree == 2:
            self.trend_head = nn.Linear(cfg.d_model, 3 * n_features)
        else:
            raise ValueError("trend_degree must be 1 or 2")
        nn.init.zeros_(self.trend_head.weight)
        nn.init.zeros_(self.trend_head.bias)

        # seasonal learned correction head (used in learned/hybrid modes)
        # shape corresponds to (nP, K, M, C, 2)
        self.season_head = nn.Linear(cfg.d_model, 2 * n_features * self.n_periods * self.bank_size * self.HM)
        nn.init.zeros_(self.season_head.weight)
        nn.init.zeros_(self.season_head.bias)

        # residual head
        self.res_head = nn.Linear(cfg.d_model, cfg.d_res)

        # stable residual operator
        self.K_res = ContractiveLowRankResidual(cfg.d_res, rank=cfg.res_rank, rho=0.99)

        # residual decoder (keep linear for theory; can swap to MLP later)
        self.res_to_y = nn.Linear(cfg.d_res, n_features)
        nn.init.zeros_(self.res_to_y.bias)

        # bank mixing logits: global per-period
        self.bank_logits = nn.Parameter(torch.zeros(self.n_periods, self.bank_size))

        # optional per-sample bank adjustment
        if cfg.bank_conditional:
            self.bank_head = nn.Linear(cfg.d_model, self.n_periods * self.bank_size)
            nn.init.zeros_(self.bank_head.weight)
            nn.init.zeros_(self.bank_head.bias)
        else:
            self.bank_head = None

        # harmonic gains (positive); initialized so softplus(g)=1
        init_g = 0.541324854612918  # softplus(init_g) ≈ 1
        self.harm_gain_param = nn.Parameter(torch.full((self.n_periods, self.HM), init_g))

        # Precompute omegas and Fourier pseudo-inverses (buffers)
        self._build_season_buffers()

    # ----------------------------
    # Fourier init buffers
    # ----------------------------
    def _build_season_buffers(self):
        """
        Build:
          season_omegas: (nP, K, M)
          season_pinv:   (nP, K, M, 2, L)   where pinv = (Phi^T Phi)^-1 Phi^T for Phi=[cos, sin]
        Time axis uses t in [-(L-1),...,0] so that t=0 aligns with x_last (phase-locked init).
        """
        L = self.cfg.seq_len
        t = (torch.arange(L, dtype=torch.float32) - (L - 1))  # (L,) last time = 0

        mult = self.bank_multipliers.float()  # (K,)
        harms = torch.arange(1, self.HM + 1, dtype=torch.float32)  # (M,)

        omegas = torch.zeros(self.n_periods, self.bank_size, self.HM, dtype=torch.float32)
        pinv = torch.zeros(self.n_periods, self.bank_size, self.HM, 2, L, dtype=torch.float32)

        I2 = torch.eye(2, dtype=torch.float32)
        for j, P in enumerate(self.periods):
            omega0 = 2.0 * math.pi / float(P)
            # omega(j,k,m) = omega0 * m * (1 + eps * mult_k)
            for k in range(self.bank_size):
                for mi in range(self.HM):
                    w = omega0 * harms[mi] * (1.0 + self.cfg.bank_eps * mult[k])
                    omegas[j, k, mi] = w

                    # Phi: (L,2)
                    c = torch.cos(w * t)
                    s = torch.sin(w * t)
                    Phi = torch.stack([c, s], dim=-1)  # (L,2)

                    G = Phi.T @ Phi  # (2,2)
                    # tiny ridge for stability if needed
                    Ginv = torch.linalg.inv(G + 1e-6 * I2)
                    pinv[j, k, mi] = (Ginv @ Phi.T)  # (2,L)

        self.register_buffer("season_omegas", omegas, persistent=True)
        self.register_buffer("season_pinv", pinv, persistent=True)

    # ----------------------------
    # Encoding
    # ----------------------------
    def _encode_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B,L,C) (already normalized if RevIN used)
        returns: (B, enc_in)
        """
        B, L, C = x.shape
        if self.cfg.encoder_mode.lower() == "flatten":
            return x.reshape(B, L * C)
        # exp_attn mode:
        ctx = self.exp_pool(x)                  # (B,C)
        delta = x[:, -1, :] - x[:, 0, :]        # (B,C)
        return torch.cat([ctx, delta], dim=-1)  # (B,2C)

    def _encode(self, x: torch.Tensor):
        feats = self._encode_features(x)
        h = self.enc(feats)
        trend_raw = self.trend_head(h)
        season_corr = self.season_head(h)
        res0 = self.res_head(h)
        return h, trend_raw, season_corr, res0

    # ----------------------------
    # Bank weights
    # ----------------------------
    def _bank_weights(self, h: torch.Tensor) -> torch.Tensor:
        """
        returns bank weights: (B, nP, K)
        """
        B = h.shape[0]
        base = self.bank_logits.unsqueeze(0).expand(B, -1, -1)  # (B,nP,K)
        if self.bank_head is not None:
            delta = self.bank_head(h).view(B, self.n_periods, self.bank_size)
            logits = base + self.cfg.bank_cond_scale * delta
        else:
            logits = base

        if self.cfg.bank_sparse:
            return sparsemax(logits, dim=-1)
        return torch.softmax(logits, dim=-1)

    # ----------------------------
    # Fourier init for season states
    # ----------------------------
    def _fourier_season_z0(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B,L,C) in normalized space
        returns z0: (B, nP, K, M, C, 2)
        """
        # pinv: (nP,K,M,2,L)
        pinv = self.season_pinv.to(device=x.device, dtype=x.dtype)
        # coeffs: (B,C,nP,K,M,2)
        coeffs = torch.einsum("blc,pkmol->bcpkmo", x, pinv)
        # -> (B,nP,K,M,C,2)
        return coeffs.permute(0, 2, 3, 4, 1, 5).contiguous()

    # ----------------------------
    # Decode season
    # ----------------------------
    def _decode_season(self, season_z0: torch.Tensor, bank_w: torch.Tensor, steps: int) -> torch.Tensor:
        """
        season_z0: (B, nP, K, M, C, 2)
        bank_w:    (B, nP, K)
        returns:   (B, steps, C)
        """
        B, nP, K, M, C, _ = season_z0.shape
        omegas = self.season_omegas.to(device=season_z0.device, dtype=season_z0.dtype)  # (nP,K,M)

        harm_gain = F.softplus(self.harm_gain_param).to(season_z0.device, season_z0.dtype)  # (nP,M)

        y = 0.0
        for j in range(nP):
            # z0_j: (B,K,M,C,2) -> (B,C,K*M,2)
            z0_j = season_z0[:, j]  # (B,K,M,C,2)
            z0_flat = z0_j.permute(0, 3, 1, 2, 4).reshape(B, C, K * M, 2)

            omegas_flat = omegas[j].reshape(K * M)  # (K*M,)
            rot = rotation_rollout(z0_flat, omegas_flat, steps=steps)  # (B,H,C,K*M,2)

            contrib = rot[..., 0]  # (B,H,C,K*M)

            # weights: bank_w (B,K) times harm_gain (M,)
            w_km = bank_w[:, j, :].unsqueeze(-1) * harm_gain[j].view(1, 1, M)  # (B,K,M)
            w_flat = w_km.reshape(B, K * M).view(B, 1, 1, K * M)

            y = y + (contrib * w_flat).sum(dim=-1)  # (B,H,C)

        return y

    # ----------------------------
    # Residual rollout
    # ----------------------------
    def _roll_residual(self, z0: torch.Tensor, steps: int) -> torch.Tensor:
        Q = self.K_res.compute_Q(z0.dtype, z0.device)
        M = self.K_res.rho() * Q
        zs = []
        z = z0
        for _ in range(steps):
            z = z @ M.T
            zs.append(z)
        return torch.stack(zs, dim=1)  # (B,H,d_res)

    # ----------------------------
    # Forward
    # ----------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, seq_len, C)
        returns: yhat (B, pred_len, C)
        """
        if self.revin is not None:
            x_in = self.revin.norm(x)
        else:
            x_in = x

        h, trend_raw, season_corr_raw, res0 = self._encode(x_in)

        B, L, C = x_in.shape
        H = self.cfg.pred_len

        # ------------------------------------------------------------
        # Trend (ANCHOR + SMALL CORRECTION)
        # ------------------------------------------------------------
        level0 = x_in[:, -1, :]
        slope0 = (x_in[:, -1, :] - x_in[:, 0, :]) / max(1, (L - 1))

        if self.cfg.trend_degree == 1:
            trend_raw = trend_raw.view(B, 2, C)
            dlevel = self.cfg.trend_level_scale * trend_raw[:, 0, :]
            dslope = self.cfg.trend_slope_scale * trend_raw[:, 1, :]
            y_trend = jordan_trend_rollout(level0 + dlevel, slope0 + dslope, steps=H)
        else:
            trend_raw = trend_raw.view(B, 3, C)
            dlevel = self.cfg.trend_level_scale * trend_raw[:, 0, :]
            dslope = self.cfg.trend_slope_scale * trend_raw[:, 1, :]
            daccel = self.cfg.trend_accel_scale * trend_raw[:, 2, :]
            y_trend = jordan_trend_rollout_degree2(level0 + dlevel, slope0 + dslope, daccel, steps=H)

        # ------------------------------------------------------------
        # Seasonality (Fourier phase-lock + bank + harmonics)
        # ------------------------------------------------------------
        bank_w = self._bank_weights(h)  # (B,nP,K)

        season_init = self.cfg.season_init.lower().strip()
        if season_init not in ["fourier", "learned", "hybrid"]:
            raise ValueError("season_init must be 'fourier', 'learned', or 'hybrid'")

        if season_init == "fourier":
            season_z0 = self._fourier_season_z0(x_in)  # (B,nP,K,M,C,2)
        else:
            season_corr = season_corr_raw.view(B, self.n_periods, self.bank_size, self.HM, C, 2)
            if season_init == "learned":
                season_z0 = season_corr
            else:
                season_z0 = self._fourier_season_z0(x_in) + self.cfg.season_corr_scale * season_corr

        y_season = self._decode_season(season_z0, bank_w=bank_w, steps=H)

        # ------------------------------------------------------------
        # Residual (stable rollout)
        # ------------------------------------------------------------
        res_seq = self._roll_residual(res0, steps=H)
        y_res = self.res_to_y(res_seq)

        yhat = y_trend + y_season + y_res

        if self.revin is not None:
            yhat = self.revin.denorm(yhat)

        return yhat

    # -------------------------
    # Logging helpers
    # -------------------------
    @torch.no_grad()
    def seasonal_bank_weights(self) -> torch.Tensor:
        # global bank weights (not conditional); for quick display only
        if self.cfg.bank_sparse:
            return sparsemax(self.bank_logits, dim=-1).detach().cpu()
        return torch.softmax(self.bank_logits, dim=-1).detach().cpu()

    @torch.no_grad()
    def harmonic_gains(self) -> torch.Tensor:
        return F.softplus(self.harm_gain_param).detach().cpu()


# -------------------------
# quick smoke test
# -------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    B, L, C = 4, 96, 7
    x = torch.randn(B, L, C)

    cfg = PLSKConfig(
        seq_len=96,
        pred_len=336,
        dataset_name="ETTm1",
        encoder_mode="exp_attn",
        bank_eps=0.01,
        bank_multipliers=(-1, 0, 1),
        bank_sparse=True,
        d_model=256,
        d_res=128,
        res_rank=8,
        trend_degree=1,
        use_revin=True,
        trend_level_scale=0.10,
        trend_slope_scale=0.01,
        season_harmonics=8,
        season_init="hybrid",
        season_corr_scale=0.10,
        bank_conditional=True,
        bank_cond_scale=0.5,
    )
    model = PLSKForecaster(n_features=C, cfg=cfg)
    yhat = model(x)
    print("yhat:", yhat.shape)
    print("global bank weights:", model.seasonal_bank_weights())
    print("harmonic gains (first period):", model.harmonic_gains()[0])
    if hasattr(model, "exp_pool") and model.exp_pool is not None:
        print("beta:", float(model.exp_pool.beta), "alpha:", float(torch.sigmoid(model.exp_pool.logit_alpha)))
    print("rho:", float(torch.sigmoid(model.K_res.rho_param)))
