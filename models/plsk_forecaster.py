# plsk_forecaster.py
# ------------------------------------------------------------
# Phase-Locked Structured Koopman Forecaster (PLSK-Forecaster)
# ------------------------------------------------------------
# NEW UPGRADES (low-param, high-ROI):
#   ✅ Analytic Fourier init for season_z0 (true phase-lock):
#        season_z0 computed by projecting detrended input onto sin/cos bases
#        (optionally + tiny learned correction)
#   ✅ Conditional sparse bank mixing (per-series weights):
#        bank logits = global_bias + linear(h) -> (B, nP, K), then sparsemax/softmax
#   ✅ Residual control term (+Bu):
#        z_{t+1} = z_t M^T + Bu, where u = linear(h) and B is tiny
#   ✅ Optional cross-period folding (for clear periods):
#        residual branch runs on block-mean series (length L/w, horizon H/w),
#        then repeats back to original resolution. Trend+Season stay full-res.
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

    # --- NEW: analytic season init + tiny correction
    season_analytic_init: bool = True
    season_analytic_detrend: bool = True
    season_analytic_demean: bool = True
    season_analytic_scale: float = 2.0  # overall projection scale (later divided by L)
    season_corr_scale: float = 0.01     # small learned correction magnitude

    # --- NEW: conditional per-series bank mixing
    bank_conditional: bool = True       # if False -> global logits only
    bank_use_global_bias: bool = True   # add learnable global bias even when conditional

    # --- NEW: residual control term (+Bu)
    residual_control: bool = True
    d_u: int = 16
    u_scale: float = 0.10               # keep small for stability

    # --- NEW: optional cross-period folding (residual branch only)
    cross_period_fold: bool = False
    fold_period: Optional[int] = None   # if None -> auto choose smallest period dividing seq_len & pred_len


# ------------------------------------------------------------
# Model
# ------------------------------------------------------------
class PLSKForecaster(nn.Module):
    """
    PLSK-Forecaster with:
      - Trend Jordan rollout (anchored baseline + small learned correction)
      - Seasonality via true phase-lock (analytic Fourier init) + oscillator bank + sparse mixing
      - Contractive residual Koopman operator (Cayley orthogonal * rho) with optional +Bu control
      - Ultra-cheap exp attention pooling encoder OR flattened window encoder
      - Optional cross-period folding for residual branch (block-mean)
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

        # seasonal correction head (tiny correction; analytic init handles main z0)
        self.season_head = nn.Linear(cfg.d_model, 2 * n_features * self.n_periods * self.bank_size)
        nn.init.zeros_(self.season_head.weight)
        nn.init.zeros_(self.season_head.bias)

        # residual head
        self.res_head = nn.Linear(cfg.d_model, cfg.d_res)

        # stable residual operator
        self.K_res = ContractiveLowRankResidual(cfg.d_res, rank=cfg.res_rank, rho=0.99)

        # residual decoder
        self.res_to_y = nn.Linear(cfg.d_res, n_features)
        nn.init.zeros_(self.res_to_y.weight)
        nn.init.zeros_(self.res_to_y.bias)

        # --- NEW: bank mixing (conditional per-series)
        if cfg.bank_conditional:
            self.bank_head = nn.Linear(cfg.d_model, self.n_periods * self.bank_size)
        else:
            self.register_parameter("bank_head", None)

        if cfg.bank_use_global_bias:
            self.bank_logits_bias = nn.Parameter(torch.zeros(self.n_periods, self.bank_size))
        else:
            self.register_parameter("bank_logits_bias", None)

        # --- NEW: residual control (+Bu)
        if cfg.residual_control:
            self.u_head = nn.Linear(cfg.d_model, cfg.d_u)
            self.u_to_res = nn.Linear(cfg.d_u, cfg.d_res, bias=False)  # B matrix
            nn.init.zeros_(self.u_to_res.weight)
        else:
            self.register_parameter("u_head", None)
            self.register_parameter("u_to_res", None)

        # --- NEW: cross-period folding selection
        self.fold_w: Optional[int] = None
        if cfg.cross_period_fold:
            w = cfg.fold_period
            if w is None:
                candidates = [p for p in self.periods if p > 1 and (cfg.seq_len % p == 0) and (cfg.pred_len % p == 0)]
                w = min(candidates) if len(candidates) > 0 else None
            if w is not None and w > 1 and (cfg.seq_len % w == 0) and (cfg.pred_len % w == 0):
                self.fold_w = int(w)

    def _encode_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B,L,C) (already normalized if RevIN used)
        returns: features (B, enc_in)
        """
        B, L, C = x.shape
        if self.cfg.encoder_mode.lower() == "flatten":
            # NOTE: flatten mode expects fixed L==cfg.seq_len
            if L != self.cfg.seq_len:
                raise ValueError(f"flatten encoder expects L={self.cfg.seq_len}, got L={L}")
            return x.reshape(B, L * C)
        # exp_attn mode:
        ctx = self.exp_pool(x)                  # (B,C)
        delta = x[:, -1, :] - x[:, 0, :]        # (B,C)
        return torch.cat([ctx, delta], dim=-1)  # (B,2C)

    def _encode_h(self, x: torch.Tensor) -> torch.Tensor:
        feats = self._encode_features(x)
        return self.enc(feats)

    def _bank_logits(self, h: torch.Tensor) -> torch.Tensor:
        """
        returns logits: (B, nP, K) or (1,nP,K) expanded to batch
        """
        B = h.shape[0]
        if self.cfg.bank_conditional:
            logits = self.bank_head(h).view(B, self.n_periods, self.bank_size)
        else:
            logits = torch.zeros(B, self.n_periods, self.bank_size, device=h.device, dtype=h.dtype)

        if self.bank_logits_bias is not None:
            logits = logits + self.bank_logits_bias.to(device=h.device, dtype=h.dtype).view(1, self.n_periods, self.bank_size)
        return logits

    def _bank_weights(self, logits: torch.Tensor) -> torch.Tensor:
        """
        logits: (B,nP,K)
        returns weights: (B,nP,K)
        """
        if self.cfg.bank_sparse:
            return sparsemax(logits, dim=-1)
        return torch.softmax(logits, dim=-1)

    def _analytic_season_z0(self, x_in: torch.Tensor) -> torch.Tensor:
        """
        True phase-lock: compute oscillator initial state by projecting input onto sin/cos bases.
        Returns season_z0_analytic: (B, nP, K, C, 2)
        """
        B, L, C = x_in.shape
        dtype = x_in.dtype
        device = x_in.device

        # detrend (remove the line from first->last), then optional demean
        x_work = x_in
        if self.cfg.season_analytic_detrend and L >= 2:
            x0 = x_in[:, 0, :]            # (B,C)
            xL = x_in[:, -1, :]           # (B,C)
            slope = (xL - x0) / max(1, (L - 1))
            i = torch.arange(L, device=device, dtype=dtype).view(1, L, 1)
            baseline = x0.unsqueeze(1) + i * slope.unsqueeze(1)  # (B,L,C)
            x_work = x_work - baseline

        if self.cfg.season_analytic_demean:
            x_work = x_work - x_work.mean(dim=1, keepdim=True)

        # time centered so last observation has t=0 (helps align z0 with forecast rollout)
        t = torch.arange(L, device=device, dtype=dtype) - (L - 1)  # (L,)

        mult = self.bank_multipliers.to(device=device, dtype=dtype)  # (K,)

        z0_all = []
        # projection scale ~ (2/L) like DFT amplitude (config provides numerator)
        proj_scale = (self.cfg.season_analytic_scale / max(1.0, float(L)))

        for P in self.periods:
            omega0 = 2.0 * math.pi / float(P)
            omegas = omega0 * (1.0 + self.cfg.bank_eps * mult)  # (K,)

            ang = t.view(L, 1) * omegas.view(1, self.bank_size)  # (L,K)
            cos = torch.cos(ang)                                  # (L,K)
            sin = torch.sin(ang)                                  # (L,K)

            # a,b: (B,C,K)
            a = torch.einsum("blc,lk->bck", x_work, cos)
            b = torch.einsum("blc,lk->bck", x_work, sin)

            z0 = proj_scale * torch.stack([a, b], dim=-1)  # (B,C,K,2)
            z0 = z0.permute(0, 2, 1, 3).contiguous()        # (B,K,C,2)
            z0_all.append(z0)

        return torch.stack(z0_all, dim=1)  # (B,nP,K,C,2)

    def _decode_season(self, season_z0: torch.Tensor, weights: torch.Tensor, steps: int) -> torch.Tensor:
        """
        season_z0: (B, nP, K, C, 2)
        weights:   (B, nP, K)
        returns:   (B, steps, C)
        """
        B, nP, K, C, _ = season_z0.shape
        mult = self.bank_multipliers.to(season_z0.device, season_z0.dtype)  # (K,)
        y = 0.0

        for j, P in enumerate(self.periods):
            omega0 = 2.0 * math.pi / float(P)
            omegas = omega0 * (1.0 + self.cfg.bank_eps * mult)  # (K,)

            # (B,K,C,2) -> (B,C,K,2)
            z0 = season_z0[:, j].permute(0, 2, 1, 3).contiguous()  # (B,C,K,2)
            rot = rotation_rollout_bank(z0, omegas=omegas, steps=steps)  # (B,H,C,K,2)

            contrib = rot[..., 0]  # (B,H,C,K) take x-coordinate

            w = weights[:, j].view(B, 1, 1, K)  # (B,1,1,K)
            y = y + (contrib * w).sum(dim=-1)   # (B,H,C)

        return y

    def _roll_residual(self, z0: torch.Tensor, steps: int, bu: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Fast rollout:
          compute Q once (one solve), then apply z <- z @ (rho*Q)^T (+ bu) for steps times.

        bu: (B, d_res) constant forcing term (already scaled), or None
        """
        Q = self.K_res.compute_Q(z0.dtype, z0.device)          # (d_res,d_res)
        M = self.K_res.rho() * Q                               # (d_res,d_res)

        zs = []
        z = z0
        for _ in range(steps):
            z = z @ M.T
            if bu is not None:
                z = z + bu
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

        B, L, C = x_in.shape
        H = self.cfg.pred_len

        # -----------------------------------
        # Encode full-resolution context
        # -----------------------------------
        h = self._encode_h(x_in)
        trend_raw = self.trend_head(h)
        season_corr_raw = self.season_head(h)  # correction only (zero-init)
        res0 = self.res_head(h)

        # bank weights (per-series)
        bank_logits = self._bank_logits(h)          # (B,nP,K)
        bank_w = self._bank_weights(bank_logits)    # (B,nP,K)

        # residual control (+Bu)
        bu_full = None
        if self.cfg.residual_control:
            u = self.u_head(h)                      # (B,d_u)
            bu_full = self.cfg.u_scale * self.u_to_res(u)  # (B,d_res)

        # ------------------------------------------------------------
        # Trend (ANCHOR + SMALL CORRECTION)  ✅ critical for 336/720
        # ------------------------------------------------------------
        level0 = x_in[:, -1, :]                                         # (B,C)
        slope0 = (x_in[:, -1, :] - x_in[:, 0, :]) / max(1, (L - 1))     # (B,C)

        if self.cfg.trend_degree == 1:
            trend_raw = trend_raw.view(B, 2, C)                         # (B,2,C)
            dlevel = self.cfg.trend_level_scale * trend_raw[:, 0, :]
            dslope = self.cfg.trend_slope_scale * trend_raw[:, 1, :]

            level = level0 + dlevel
            slope = slope0 + dslope
            y_trend = jordan_trend_rollout(level, slope, steps=H)       # (B,H,C)

        else:
            trend_raw = trend_raw.view(B, 3, C)                         # (B,3,C)
            dlevel = self.cfg.trend_level_scale * trend_raw[:, 0, :]
            dslope = self.cfg.trend_slope_scale * trend_raw[:, 1, :]
            daccel = self.cfg.trend_accel_scale * trend_raw[:, 2, :]

            level = level0 + dlevel
            slope = slope0 + dslope
            accel = daccel                                              # baseline accel = 0
            y_trend = jordan_trend_rollout_degree2(level, slope, accel, steps=H)

        # ------------------------------------------------------------
        # Seasonality (TRUE phase-lock + bank + conditional sparse mixing)
        # ------------------------------------------------------------
        if self.cfg.season_analytic_init:
            season_z0 = self._analytic_season_z0(x_in)  # (B,nP,K,C,2)
            season_corr = season_corr_raw.view(B, self.n_periods, self.bank_size, C, 2)
            season_z0 = season_z0 + self.cfg.season_corr_scale * season_corr
        else:
            season_z0 = season_corr_raw.view(B, self.n_periods, self.bank_size, C, 2)

        y_season = self._decode_season(season_z0, weights=bank_w, steps=H)  # (B,H,C)

        # ------------------------------------------------------------
        # Residual (stable + fast rollout) + optional cross-period folding
        # ------------------------------------------------------------
        if self.fold_w is not None:
            # Residual-only folding: run residual on block-mean series, then repeat.
            w = self.fold_w
            assert (L % w == 0) and (H % w == 0)
            Lb = L // w
            Hb = H // w

            x_block = x_in.view(B, Lb, w, C).mean(dim=2)  # (B,Lb,C)

            h_b = self._encode_h(x_block)
            res0_b = self.res_head(h_b)

            bu_b = None
            if self.cfg.residual_control:
                u_b = self.u_head(h_b)
                bu_b = self.cfg.u_scale * self.u_to_res(u_b)  # (B,d_res)

            res_seq_b = self._roll_residual(res0_b, steps=Hb, bu=bu_b)  # (B,Hb,d_res)
            y_res_b = self.res_to_y(res_seq_b)                          # (B,Hb,C)
            y_res = y_res_b.repeat_interleave(w, dim=1)                 # (B,H,C)
        else:
            res_seq = self._roll_residual(res0, steps=H, bu=bu_full)     # (B,H,d_res)
            y_res = self.res_to_y(res_seq)                               # (B,H,C)

        yhat = y_trend + y_season + y_res

        if self.revin is not None:
            yhat = self.revin.denorm(yhat)

        return yhat

    # Debugging/logging helper
    @torch.no_grad()
    def seasonal_bank_weights(self, x: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        If x provided: returns per-series weights (B,nP,K).
        Else: returns global bias weights only (1,nP,K) if available, otherwise None.
        """
        if x is None:
            if self.bank_logits_bias is None:
                return torch.empty(0)
            logits = self.bank_logits_bias.unsqueeze(0)
            if self.cfg.bank_sparse:
                return sparsemax(logits, dim=-1).cpu()
            return torch.softmax(logits, dim=-1).cpu()

        if self.revin is not None:
            x_in = self.revin.norm(x)
        else:
            x_in = x
        h = self._encode_h(x_in)
        logits = self._bank_logits(h)
        w = self._bank_weights(logits)
        return w.detach().cpu()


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

        # NEW switches
        season_analytic_init=True,
        season_corr_scale=0.01,
        bank_conditional=True,
        bank_use_global_bias=True,
        residual_control=True,
        d_u=16,
        u_scale=0.10,

        # optional: residual-only folding (auto-picks smallest period dividing L and H)
        cross_period_fold=True,
        fold_period=None,
    )

    model = PLSKForecaster(n_features=C, cfg=cfg)
    yhat = model(x)
    print("yhat:", yhat.shape)
    print("fold_w:", model.fold_w)
    w = model.seasonal_bank_weights(x)
    print("bank weights:", w.shape, "example[0]:", w[0])
    if hasattr(model, "exp_pool") and model.exp_pool is not None:
        print("beta:", float(model.exp_pool.beta), "alpha:", float(torch.sigmoid(model.exp_pool.logit_alpha)))
    print("rho:", float(torch.sigmoid(model.K_res.rho_param)))
