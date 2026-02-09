# plsk_forecaster.py
# ------------------------------------------------------------
# Phase-Locked Structured Koopman Forecaster (PLSK-Forecaster)
# ------------------------------------------------------------
# UPDATED (important stability + speed fixes):
#   ✅ 2-parameter exponential attention pooling (learnable EMA-like):
#        w_t ∝ exp(β t) and learnable mix α between EMA context and last value
#   ✅ Frequency bank + sparse mixing for seasonality:
#        ω_bank = ω0 * (1 + m*eps), m ∈ {…} with learnable sparse weights (sparsemax)
#   ✅ Trend stabilization (CRITICAL for long horizons 336/720):
#        trend is ANCHORED to (last value + window slope) + SMALL learned correction
#        and trend_head is zero-initialized (prevents huge k*slope blow-ups at init)
#   ✅ Residual speed fix:
#        compute Cayley Q ONCE per forward rollout, then use matmul each step
#        (no 720 solves per batch)
#
# Direct multi-horizon: predicts all steps 1..pred_len in one forward.
# Decomposition:
#   ŷ = y_trend (Jordan anchored) + y_season (phase-locked rotations + bank) + y_res (stable residual)
#
# Input:  x of shape (B, seq_len, C)
# Output: yhat of shape (B, pred_len, C)
# ------------------------------------------------------------

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn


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
    # y_{t+k} = level + k*slope
    k = torch.arange(1, steps + 1, device=level.device, dtype=level.dtype).view(1, steps, 1)
    return level.unsqueeze(1) + k * slope.unsqueeze(1)

def jordan_trend_rollout_degree2(level: torch.Tensor, slope: torch.Tensor, accel: torch.Tensor, steps: int) -> torch.Tensor:
    # y_{t+k} = level + k*slope + (k*(k-1)/2)*accel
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

    Parameters: beta, logit_alpha (2 scalars).
    """
    def __init__(self, init_beta: float = 0.0, init_alpha: float = 0.5):
        super().__init__()
        self.beta = nn.Parameter(torch.tensor(float(init_beta)))
        init_alpha = float(torch.tensor(init_alpha).clamp(1e-4, 1 - 1e-4))
        self.logit_alpha = nn.Parameter(torch.logit(torch.tensor(init_alpha)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, L, C)
        returns context: (B, C)
        """
        B, L, C = x.shape
        # time index centered at last for stability: t in [-(L-1), ..., 0]
        t = torch.arange(L, device=x.device, dtype=x.dtype) - (L - 1)
        logits = self.beta * t  # (L,)
        w = torch.softmax(logits, dim=0).view(1, L, 1)
        ema = (w * x).sum(dim=1)     # (B,C)
        x_last = x[:, -1, :]         # (B,C)
        alpha = torch.sigmoid(self.logit_alpha)
        return alpha * x_last + (1 - alpha) * ema


# ------------------------------------------------------------
# Seasonal rotations with a frequency bank + sparse mixing
# ------------------------------------------------------------
def rotation_rollout_bank(z0: torch.Tensor, omegas: torch.Tensor, steps: int) -> torch.Tensor:
    """
    z0:     (B, C, K, 2)  where K = bank size
    omegas: (K,) angular frequencies
    returns: (B, steps, C, K, 2)
    """
    B, C, K, _ = z0.shape
    k = torch.arange(1, steps + 1, device=z0.device, dtype=z0.dtype).view(1, steps, 1, 1)  # (1,H,1,1)
    omega = omegas.view(1, 1, 1, K)  # (1,1,1,K)
    ang = k * omega                  # (1,H,1,K)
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
    z_next = rho * Q z, with Q orthogonal via Cayley transform of a skew-symmetric A.
    A = U V^T - V U^T   (rank <= 2r)
    Q = (I - A)^{-1}(I + A)  => ||Q||2 = 1  (when invertible), so ||rho Q||2 = rho.

    IMPORTANT (speed): Use compute_Q() once per rollout, then matmul each step.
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
        """
        Q = (I - A)^{-1}(I + A)
        Differentiable; call ONCE per forward rollout.
        """
        A = self._A().to(device=device, dtype=dtype)
        I = torch.eye(self.d, device=device, dtype=dtype)
        return torch.linalg.solve(I - A, I + A)  # (d,d)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        One-step (kept for completeness). For long rollouts use compute_Q once + matmul.
        """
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

    # trend correction scales (CRITICAL for stability on 336/720)
    trend_level_scale: float = 0.10
    trend_slope_scale: float = 0.01
    trend_accel_scale: float = 0.001  # only used for degree-2

    # normalization
    use_revin: bool = True

    # dataset periods
    periods: Optional[List[int]] = None
    dataset_name: Optional[str] = None

    # encoder mode
    encoder_mode: str = "exp_attn"  # "exp_attn" or "flatten"
    exp_attn_init_beta: float = 0.0
    exp_attn_init_alpha: float = 0.5

    # frequency bank
    bank_eps: float = 0.01
    bank_multipliers: Tuple[int, ...] = (-1, 0, 1)
    bank_sparse: bool = True


# ------------------------------------------------------------
# Model
# ------------------------------------------------------------
class PLSKForecaster(nn.Module):
    """
    PLSK-Forecaster with:
      - Trend Jordan rollout (anchored baseline + small learned correction)
      - Seasonal phase-locked oscillator bank + sparse mixing
      - Contractive residual Koopman operator (Cayley orthogonal * rho)
      - Ultra-cheap exp attention pooling encoder OR flattened window encoder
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

        self.revin = RevIN(n_features) if cfg.use_revin else None

        # --- Encoder input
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

        # trend head (learns corrections; we zero-init to avoid blow-up at init)
        if cfg.trend_degree == 1:
            self.trend_head = nn.Linear(cfg.d_model, 2 * n_features)  # dlevel, dslope
        elif cfg.trend_degree == 2:
            self.trend_head = nn.Linear(cfg.d_model, 3 * n_features)  # dlevel, dslope, daccel
        else:
            raise ValueError("trend_degree must be 1 or 2")
        nn.init.zeros_(self.trend_head.weight)
        nn.init.zeros_(self.trend_head.bias)

        # seasonal head: per period, per bank element, 2D oscillator per channel
        self.season_head = nn.Linear(cfg.d_model, 2 * n_features * self.n_periods * self.bank_size)

        # residual head
        self.res_head = nn.Linear(cfg.d_model, cfg.d_res)

        # stable residual operator
        self.K_res = ContractiveLowRankResidual(cfg.d_res, rank=cfg.res_rank, rho=0.99)

        # residual decoder
        self.res_to_y = nn.Linear(cfg.d_res, n_features)
        nn.init.zeros_(self.res_to_y.bias)

        # bank mixing logits: global per-period (tiny, encourages identifiability)
        self.bank_logits = nn.Parameter(torch.zeros(self.n_periods, self.bank_size))

        # optional: scalar projection of oscillator (kept fixed to x-coordinate by default)
        self.learn_season_proj = False
        if self.learn_season_proj:
            self.season_proj = nn.Parameter(torch.tensor([1.0, 0.0]).view(1, 1, 1, 1, 2))
        else:
            self.register_parameter("season_proj", None)

    def _encode_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B,L,C) (already normalized if RevIN used)
        returns: features (B, enc_in)
        """
        B, L, C = x.shape
        if self.cfg.encoder_mode.lower() == "flatten":
            return x.reshape(B, L * C)
        # exp_attn mode:
        ctx = self.exp_pool(x)                  # (B,C)
        delta = x[:, -1, :] - x[:, 0, :]        # (B,C)
        return torch.cat([ctx, delta], dim=-1)  # (B,2C)

    def _encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feats = self._encode_features(x)
        h = self.enc(feats)
        trend_raw = self.trend_head(h)
        season_raw = self.season_head(h)
        res0 = self.res_head(h)
        return trend_raw, season_raw, res0

    def _bank_weights(self) -> torch.Tensor:
        if self.cfg.bank_sparse:
            return sparsemax(self.bank_logits, dim=-1)
        return torch.softmax(self.bank_logits, dim=-1)

    def _decode_season(self, season_z0: torch.Tensor, steps: int) -> torch.Tensor:
        """
        season_z0: (B, nP, K, C, 2)
        returns:   (B, steps, C)
        """
        B, nP, K, C, _ = season_z0.shape
        weights = self._bank_weights().to(season_z0.device, season_z0.dtype)  # (nP,K)
        mult = self.bank_multipliers.to(season_z0.device, season_z0.dtype)    # (K,)

        y = 0.0
        for j, P in enumerate(self.periods):
            omega0 = 2.0 * math.pi / float(P)
            omegas = omega0 * (1.0 + self.cfg.bank_eps * mult)  # (K,)

            # (B,K,C,2) -> (B,C,K,2)
            z0 = season_z0[:, j].permute(0, 2, 1, 3).contiguous()  # (B,C,K,2)
            rot = rotation_rollout_bank(z0, omegas=omegas, steps=steps)  # (B,H,C,K,2)

            if self.learn_season_proj:
                contrib = (rot * self.season_proj).sum(dim=-1)  # (B,H,C,K)
            else:
                contrib = rot[..., 0]  # (B,H,C,K)

            w = weights[j].view(1, 1, 1, K)
            y = y + (contrib * w).sum(dim=-1)  # sum over K -> (B,H,C)

        return y

    def _roll_residual(self, z0: torch.Tensor, steps: int) -> torch.Tensor:
        """
        Fast rollout:
          compute Q once (one solve), then apply z <- z @ (rho*Q)^T for steps times.
        """
        Q = self.K_res.compute_Q(z0.dtype, z0.device)   # (d_res,d_res)  ✅ 1 solve
        M = self.K_res.rho() * Q                        # (d_res,d_res)

        zs = []
        z = z0
        for _ in range(steps):
            z = z @ M.T                                  # ✅ matmul only
            zs.append(z)
        return torch.stack(zs, dim=1)  # (B,H,d_res)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, seq_len, C)
        returns: yhat (B, pred_len, C)
        """
        if self.revin is not None:
            x_in = self.revin.norm(x)
        else:
            x_in = x

        trend_raw, season_raw, res0 = self._encode(x_in)

        B, L, C = x_in.shape
        H = self.cfg.pred_len

        # ------------------------------------------------------------
        # Trend (ANCHOR + SMALL CORRECTION)  ✅ critical for 336/720
        # ------------------------------------------------------------
        # baseline:
        level0 = x_in[:, -1, :]                              # (B,C)
        slope0 = (x_in[:, -1, :] - x_in[:, 0, :]) / max(1, (L - 1))  # (B,C)

        if self.cfg.trend_degree == 1:
            trend_raw = trend_raw.view(B, 2, C)              # (B,2,C): dlevel, dslope
            dlevel = self.cfg.trend_level_scale * trend_raw[:, 0, :]
            dslope = self.cfg.trend_slope_scale * trend_raw[:, 1, :]

            level = level0 + dlevel
            slope = slope0 + dslope
            y_trend = jordan_trend_rollout(level, slope, steps=H)  # (B,H,C)

        else:
            trend_raw = trend_raw.view(B, 3, C)              # dlevel, dslope, daccel
            dlevel = self.cfg.trend_level_scale * trend_raw[:, 0, :]
            dslope = self.cfg.trend_slope_scale * trend_raw[:, 1, :]
            daccel = self.cfg.trend_accel_scale * trend_raw[:, 2, :]

            level = level0 + dlevel
            slope = slope0 + dslope
            accel = daccel                                  # baseline accel = 0
            y_trend = jordan_trend_rollout_degree2(level, slope, accel, steps=H)

        # ------------------------------------------------------------
        # Seasonality (frequency bank + sparse mixing)
        # ------------------------------------------------------------
        season_z0 = season_raw.view(B, self.n_periods, self.bank_size, C, 2)
        y_season = self._decode_season(season_z0, steps=H)   # (B,H,C)

        # ------------------------------------------------------------
        # Residual (stable + fast rollout)
        # ------------------------------------------------------------
        res_seq = self._roll_residual(res0, steps=H)          # (B,H,d_res)
        y_res = self.res_to_y(res_seq)                        # (B,H,C)

        yhat = y_trend + y_season + y_res

        if self.revin is not None:
            yhat = self.revin.denorm(yhat)

        return yhat

    # Debugging/logging helper
    @torch.no_grad()
    def seasonal_bank_weights(self) -> torch.Tensor:
        return self._bank_weights().detach().cpu()


# -------------------------
# quick smoke test
# -------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    B, L, C = 4, 96, 7
    x = torch.randn(B, L, C)

    cfg = PLSKConfig(
        seq_len=96,
        pred_len=720,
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
    )
    model = PLSKForecaster(n_features=C, cfg=cfg)
    yhat = model(x)
    print("yhat:", yhat.shape)
    print("bank weights:", model.seasonal_bank_weights())
    if hasattr(model, "exp_pool") and model.exp_pool is not None:
        print("beta:", float(model.exp_pool.beta), "alpha:", float(torch.sigmoid(model.exp_pool.logit_alpha)))
    print("rho:", float(torch.sigmoid(model.K_res.rho_param)))
