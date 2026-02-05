# esikai_corrflow.py
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .esikai import eSIKAE


# ----------------------------
# Small output container (fo.mu compatibility)
# ----------------------------
@dataclass
class ForecastOut:
    mu: torch.Tensor                    # [B,H,C]
    extra: Optional[Dict[str, torch.Tensor]] = None


# ----------------------------
# Utilities: correlation (keep exact; already cheap)
# ----------------------------
def _corrcoef(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    x: [N,C] -> corr: [C,C]
    """
    N, C = x.shape
    if N < 2:
        return x.new_zeros(C, C)

    x = x - x.mean(dim=0, keepdim=True)
    cov = (x.T @ x) / (N - 1 + eps)
    var = cov.diag().clamp_min(eps)
    std = var.sqrt()
    corr = cov / (std[:, None] * std[None, :] + eps)
    return corr


def _pick_horizons(H: int, max_h: int, device) -> torch.Tensor:
    if (max_h is None) or (max_h <= 0) or (max_h >= H):
        return torch.arange(H, device=device)
    return torch.linspace(0, H - 1, steps=max_h, device=device).long().unique()


def corr_matrix_loss(
    pred: torch.Tensor,
    true: torch.Tensor,
    eps: float = 1e-6,
    max_h: int = 8,
) -> torch.Tensor:
    """
    pred,true: [B,H,C]
    Compute corr loss on <= max_h horizons.
    """
    B, H, C = pred.shape
    if H <= 1:
        return pred.new_zeros(())

    hs = _pick_horizons(H, max_h=max_h, device=pred.device)
    loss = pred.new_zeros(())
    for h in hs.tolist():
        Cp = _corrcoef(pred[:, h, :], eps=eps)
        Ct = _corrcoef(true[:, h, :], eps=eps).detach()
        loss = loss + (Cp - Ct).pow(2).mean()
    return loss / max(1, int(hs.numel()))


# ----------------------------
# FAST HSIC via Random Fourier Features (no cdist)
# ----------------------------
class HSIC_RFF(nn.Module):
    """
    Fast HSIC approximation using Random Fourier Features for an RBF kernel.

    For 1D inputs (our per-channel scalar samples), we use:
      z(x) = sqrt(2/m) * cos(w*x + b), w~N(0, 1/sigma^2), b~U[0,2pi]
    HSIC ≈ || (Zx_centered^T Zy_centered) ||_F^2 / (N-1)^2

    This is O(N*m) instead of O(N^2).
    """
    def __init__(self, m: int = 32, sigma: float = 1.0):
        super().__init__()
        self.m = int(m)
        self.sigma = float(sigma)

        # For 1D, W is [1, m]
        W = torch.randn(1, self.m) / max(self.sigma, 1e-6)
        b = 2.0 * math.pi * torch.rand(self.m)
        self.register_buffer("W", W)
        self.register_buffer("b", b)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N,1] or [N] -> [N,m]
        if x.ndim == 1:
            x = x.unsqueeze(-1)
        z = x @ self.W + self.b  # [N,m]
        z = torch.cos(z) * math.sqrt(2.0 / self.m)
        return z

    def forward(self, x: torch.Tensor, y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        # x,y: [N,1] or [N]
        N = x.shape[0]
        if N < 3:
            return x.new_zeros(())

        Zx = self.features(x)
        Zy = self.features(y)

        Zx = Zx - Zx.mean(dim=0, keepdim=True)
        Zy = Zy - Zy.mean(dim=0, keepdim=True)

        # cross-cov in feature space
        C = (Zx.T @ Zy) / (N - 1 + eps)              # [m,m]
        hsic = (C * C).sum()                         # Frobenius norm squared
        return hsic


def _maybe_subsample_batch(x: torch.Tensor, cap: int) -> torch.Tensor:
    if (cap is None) or (cap <= 0):
        return x
    B = x.shape[0]
    if B <= cap:
        return x
    idx = torch.randperm(B, device=x.device)[:cap]
    return x[idx]


def hsic_pairwise_match_loss_rff(
    pred: torch.Tensor,
    true: torch.Tensor,
    hsic_rff: HSIC_RFF,
    n_pairs: int = 16,
    eps: float = 1e-6,
    max_h: int = 4,
    batch_cap: int = 128,
) -> torch.Tensor:
    """
    pred,true: [B,H,C]
    FAST:
      - no cdist
      - horizon subset
      - batch subsample
    """
    B, H, C = pred.shape
    if C < 2 or H < 1 or B < 3:
        return pred.new_zeros(())

    pred_s = _maybe_subsample_batch(pred, batch_cap)
    true_s = _maybe_subsample_batch(true, batch_cap)

    hs = _pick_horizons(H, max_h=max_h, device=pred.device)
    pairs = torch.randint(0, C, (n_pairs, 2), device=pred.device)

    loss = pred.new_zeros(())
    denom_pairs = 0
    for h in hs.tolist():
        lh = pred.new_zeros(())
        used = 0
        for k in range(n_pairs):
            i, j = int(pairs[k, 0].item()), int(pairs[k, 1].item())
            if i == j:
                continue
            hp = hsic_rff(pred_s[:, h, i], pred_s[:, h, j], eps=eps)
            ht = hsic_rff(true_s[:, h, i], true_s[:, h, j], eps=eps).detach()
            lh = lh + (hp - ht).pow(2)
            used += 1
        if used > 0:
            loss = loss + lh / used
            denom_pairs += 1

    return loss / max(1, denom_pairs)


# ----------------------------
# Conditional RealNVP across CHANNELS (odd-channel fix kept)
# ----------------------------
class CondR_NVP(nn.Module):
    def __init__(self, d: int, k: int, hidden: int, cond_dim: int, s_clamp: float = 2.0):
        super().__init__()
        self.d, self.k = d, k
        self.cond_dim = cond_dim
        self.s_clamp = float(s_clamp)

        out_dim = d - k
        self.net = nn.Sequential(
            nn.Linear(k + cond_dim, hidden),
            nn.LeakyReLU(),
            nn.Linear(hidden, hidden),
            nn.LeakyReLU(),
            nn.Linear(hidden, 2 * out_dim),
        )

    def _split(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x1, x2 = x[:, : self.k], x[:, self.k :]
        return x1, x2

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x1, x2 = self._split(x)
        h = torch.cat([x1, cond], dim=-1)
        st = self.net(h)
        s, t = st.chunk(2, dim=-1)
        s = torch.tanh(s) * self.s_clamp
        y1 = x1
        y2 = x2 * torch.exp(s) + t
        y = torch.cat([y1, y2], dim=-1)
        logdet = s.sum(dim=-1)
        return y, logdet

    def inverse(self, y: torch.Tensor, cond: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        y1, y2 = self._split(y)
        h = torch.cat([y1, cond], dim=-1)
        st = self.net(h)
        s, t = st.chunk(2, dim=-1)
        s = torch.tanh(s) * self.s_clamp
        x1 = y1
        x2 = (y2 - t) * torch.exp(-s)
        x = torch.cat([x1, x2], dim=-1)
        logdet = -s.sum(dim=-1)
        return x, logdet


class StackedCondNVP(nn.Module):
    """
    Odd-channel safe:
      - alternate k between floor/ceil
      - do NOT flip
    """
    def __init__(self, d: int, hidden: int, n_layers: int, cond_dim: int, s_clamp: float = 2.0):
        super().__init__()
        k0 = d // 2
        k1 = d - k0
        self.layers = nn.ModuleList([
            CondR_NVP(d=d, k=(k0 if (i % 2 == 0) else k1), hidden=hidden, cond_dim=cond_dim, s_clamp=s_clamp)
            for i in range(n_layers)
        ])

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logdet = x.new_zeros(x.shape[0])
        z = x
        for layer in self.layers:
            z, ld = layer(z, cond=cond)
            logdet = logdet + ld
        return z, logdet

    def inverse(self, z: torch.Tensor, cond: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logdet = z.new_zeros(z.shape[0])
        x = z
        for layer in reversed(self.layers):
            x, ld = layer.inverse(x, cond=cond)
            logdet = logdet + ld
        return x, logdet


# ----------------------------
# Context summarizer + horizon embedding (cheap)
# ----------------------------
class ContextSummaryNet(nn.Module):
    def __init__(self, C: int, cond_dim: int = 64, hidden: int = 128):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(2 * C, hidden),
            nn.ReLU(),
            nn.Linear(hidden, cond_dim),
        )

    def forward(self, x_context: torch.Tensor) -> torch.Tensor:
        mu = x_context.mean(dim=1)
        sd = x_context.std(dim=1, correction=0).clamp_min(1e-6)
        return self.proj(torch.cat([mu, sd], dim=-1))


class HorizonEmbed(nn.Module):
    def __init__(self, time_dim: int = 16, hidden: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, time_dim),
        )

    def forward(self, H: int, device, dtype) -> torch.Tensor:
        t = torch.linspace(0.0, 1.0, H, device=device, dtype=dtype).unsqueeze(-1)
        feats = torch.cat([torch.sin(2 * math.pi * t), torch.cos(2 * math.pi * t)], dim=-1)
        return self.mlp(feats)


# ----------------------------
# Main wrapper model
# ----------------------------
class eSIKAE_CorrFlowTSF(nn.Module):
    def __init__(
        self,
        context_len: int,
        pred_len: int,
        channels: int,
        core_hidden_dim: int = 64,
        core_layers: int = 3,
        core_rank: int = 16,
        core_residual: bool | str = "scalar",
        core_flow: str = "RNVP",
        device: str = "cpu",
        # dependence flow
        dep_cond_dim: int = 64,
        dep_time_dim: int = 16,
        dep_hidden: int = 128,
        dep_layers: int = 4,
        dep_s_clamp: float = 2.0,
        # dependence losses
        corr_max_h: int = 8,
        hsic_pairs: int = 16,
        hsic_max_h: int = 4,
        hsic_batch_cap: int = 128,
        hsic_rff_dim: int = 32,
        hsic_rff_sigma: float = 1.0,
    ):
        super().__init__()
        self.context_len = int(context_len)
        self.pred_len = int(pred_len)
        self.channels = int(channels)
        self.device = device

        # training loop uses this to disable manual RevIN
        self.revin = True

        # speed knobs
        self.corr_max_h = int(corr_max_h)
        self.hsic_pairs = int(hsic_pairs)
        self.hsic_max_h = int(hsic_max_h)
        self.hsic_batch_cap = int(hsic_batch_cap)

        # core per-channel forecaster
        self.core = eSIKAE(
            input_dim=self.context_len,
            hidden_dim=core_hidden_dim,
            n_layers_encoder=core_layers,
            rank=core_rank,
            residual=core_residual,
            flow=core_flow,
            device=device,
            n_seasonal_pairs=0,
            use_latent_residual=True,
        )

        self.ctx_net = ContextSummaryNet(C=self.channels, cond_dim=dep_cond_dim, hidden=dep_hidden)
        self.h_emb = HorizonEmbed(time_dim=dep_time_dim, hidden=dep_hidden)

        self.dep_flow = StackedCondNVP(
            d=self.channels,
            hidden=dep_hidden,
            n_layers=dep_layers,
            cond_dim=dep_cond_dim + dep_time_dim,
            s_clamp=dep_s_clamp,
        )

        # fast HSIC module (no cdist)
        self.hsic_rff = HSIC_RFF(m=hsic_rff_dim, sigma=hsic_rff_sigma)

    def _core_mu_forecast(self, x_context: torch.Tensor) -> torch.Tensor:
        B, L, C = x_context.shape
        assert L == self.context_len and C == self.channels

        steps = math.ceil(self.pred_len / L)

        x_flat = x_context.permute(0, 2, 1).reshape(B * C, L)  # [B*C,L]
        z = self.core.encode(x_flat)

        zs = []
        for _ in range(steps):
            z = self.core.one_step_ahead(z)
            zs.append(z)

        z_stack = torch.stack(zs, dim=1).reshape(B * C * steps, L)
        xw = self.core.decode(z_stack, use_residual=True)

        mu = xw.reshape(B, C, steps * L)[:, :, : self.pred_len].permute(0, 2, 1)
        return mu

    def forward(self, x_context: torch.Tensor) -> ForecastOut:
        mu = self._core_mu_forecast(x_context)
        return ForecastOut(mu=mu)

    def _cond_for_all_horizons(self, x_context: torch.Tensor) -> torch.Tensor:
        B, L, C = x_context.shape
        cond = self.ctx_net(x_context)  # [B,cond_dim]
        he = self.h_emb(self.pred_len, device=x_context.device, dtype=x_context.dtype)  # [H,time_dim]
        he = he.unsqueeze(0).expand(B, -1, -1)
        condBH = cond.unsqueeze(1).expand(B, self.pred_len, -1)
        cond_full = torch.cat([condBH, he], dim=-1)  # [B,H,cond_dim+time_dim]
        return cond_full.reshape(B * self.pred_len, -1)

    def depflow_residual_nll(self, x_context: torch.Tensor, mu: torch.Tensor, y_future: torch.Tensor) -> torch.Tensor:
        e = (y_future - mu)  # [B,H,C]
        B, H, C = e.shape
        e2d = e.reshape(B * H, C)
        cond2d = self._cond_for_all_horizons(x_context)

        u, logdet = self.dep_flow.inverse(e2d, cond=cond2d)
        nll = 0.5 * (u.pow(2).sum(dim=-1)) - logdet
        return nll.mean()

    @torch.no_grad()
    def sample_residuals(self, x_context: torch.Tensor, n_samples: int = 1) -> torch.Tensor:
        B, L, C = x_context.shape
        H = self.pred_len
        cond2d = self._cond_for_all_horizons(x_context)

        outs = []
        for _ in range(n_samples):
            u = torch.randn(B * H, C, device=x_context.device, dtype=x_context.dtype)
            e2d, _ = self.dep_flow.forward(u, cond=cond2d)
            outs.append(e2d.reshape(B, H, C))
        return torch.stack(outs, dim=0)

    def loss(
        self,
        x_context: torch.Tensor,
        y_future: torch.Tensor,
        distill_weight: float = 0.0,
        global_stab_weight: float = 0.0,
        depflow_weight: float = 1.0,
        corr_weight: float = 1.0,
        hsic_weight: float = 0.1,
    ) -> Tuple[torch.Tensor, ForecastOut]:
        mu = self._core_mu_forecast(x_context)
        base_mse = F.mse_loss(mu, y_future)

        resid_nll = self.depflow_residual_nll(x_context, mu, y_future)

        e_true = (y_future - mu).detach()
        e_samp = self.sample_residuals(x_context, n_samples=1)[0]

        corr_l = corr_matrix_loss(e_samp, e_true, max_h=self.corr_max_h)

        hsic_l = hsic_pairwise_match_loss_rff(
            e_samp, e_true,
            hsic_rff=self.hsic_rff,
            n_pairs=self.hsic_pairs,
            max_h=self.hsic_max_h,
            batch_cap=self.hsic_batch_cap,
        )

        total = base_mse + depflow_weight * resid_nll + corr_weight * corr_l + hsic_weight * hsic_l

        fo = ForecastOut(mu=mu, extra={
            "base_mse": base_mse.detach(),
            "resid_nll": resid_nll.detach(),
            "corr_loss": corr_l.detach(),
            "hsic_loss": hsic_l.detach(),
        })
        return total, fo
