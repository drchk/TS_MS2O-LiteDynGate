# models/esikae_xt5_fast.py
# ============================================================
# eSIKAE_XT5Fast
# - Drop-in vector Koopman model (expects x as [B, L] where L=seq_len)
# - Fast upgrades for: (1) conditional operator, (2) continuous-time generator,
#   (3) optional spline couplings, (4) spectral latent filter, (5) rollout loss utils.
#
# IMPORTANT:
# - This is still a "vector" model (per channel window). To use cross-channel conditioning,
#   call forecast(x_context=[B,L,C]) or loss_forecast(...). If you only call forward([B,L]),
#   it behaves like legacy.
# ============================================================

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Dict, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
#                 Flow building blocks (fast)
# ============================================================

def _split_even_odd(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    # x1 = even indices, x2 = odd indices
    return x[:, ::2], x[:, 1::2]

def _merge_even_odd(x1: torch.Tensor, x2: torch.Tensor, d: int) -> torch.Tensor:
    out = x1.new_zeros((x1.size(0), d))
    out[:, ::2] = x1
    out[:, 1::2] = x2
    return out

def _split_half(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    h = x.shape[1] // 2
    return x[:, :h], x[:, h:]

def _merge_half(x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
    return torch.cat([x1, x2], dim=-1)


class NICE(nn.Module):
    """Additive coupling (logdet = 0)."""
    def __init__(self, d: int, k: int, hidden: int, even_odd: bool = False):
        super().__init__()
        self.d = int(d)
        self.k = int(k)
        self.even_odd = bool(even_odd)

        self.net = nn.Sequential(
            nn.Linear(k, hidden),
            nn.LeakyReLU(0.01),
            nn.Linear(hidden, d - k),
        )

    def forward(self, x: torch.Tensor, flip: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.even_odd:
            x1, x2 = _split_even_odd(x)
        else:
            x1, x2 = _split_half(x)

        if flip:
            x1, x2 = x2, x1

        z1 = x1
        z2 = x2 + self.net(x1)

        if flip:
            z1, z2 = z2, z1

        z = _merge_even_odd(z1, z2, self.d) if self.even_odd else _merge_half(z1, z2)
        logdet = x.new_zeros((x.size(0),))
        return z, logdet

    def inverse(self, z: torch.Tensor, flip: bool = False) -> torch.Tensor:
        if self.even_odd:
            z1, z2 = _split_even_odd(z)
        else:
            z1, z2 = _split_half(z)

        if flip:
            z1, z2 = z2, z1

        x1 = z1
        x2 = z2 - self.net(z1)

        if flip:
            x1, x2 = x2, x1

        x = _merge_even_odd(x1, x2, self.d) if self.even_odd else _merge_half(x1, x2)
        return x


class RealNVP(nn.Module):
    """Affine coupling."""
    def __init__(self, d: int, k: int, hidden: int, even_odd: bool = False, s_clamp: float = 2.5):
        super().__init__()
        self.d = int(d)
        self.k = int(k)
        self.even_odd = bool(even_odd)
        self.s_clamp = float(s_clamp)

        self.net = nn.Sequential(
            nn.Linear(k, hidden),
            nn.LeakyReLU(0.01),
            nn.Linear(hidden, (d - k) * 2),
        )

    def _st(self, x1: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        st = self.net(x1)
        s, t = st.chunk(2, dim=-1)
        s = self.s_clamp * torch.tanh(s / self.s_clamp)
        return s, t

    def forward(self, x: torch.Tensor, flip: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.even_odd:
            x1, x2 = _split_even_odd(x)
        else:
            x1, x2 = _split_half(x)

        if flip:
            x1, x2 = x2, x1

        s, t = self._st(x1)
        z1 = x1
        z2 = x2 * torch.exp(s) + t
        logdet = s.sum(dim=-1)

        if flip:
            z1, z2 = z2, z1

        z = _merge_even_odd(z1, z2, self.d) if self.even_odd else _merge_half(z1, z2)
        return z, logdet

    def inverse(self, z: torch.Tensor, flip: bool = False) -> torch.Tensor:
        if self.even_odd:
            z1, z2 = _split_even_odd(z)
        else:
            z1, z2 = _split_half(z)

        if flip:
            z1, z2 = z2, z1

        s, t = self._st(z1)
        x1 = z1
        x2 = (z2 - t) * torch.exp(-s)

        if flip:
            x1, x2 = x2, x1

        x = _merge_even_odd(x1, x2, self.d) if self.even_odd else _merge_half(x1, x2)
        return x


# ============================================================
# Optional: Rational-Quadratic Spline coupling (NSF-lite)
# (Kept optional; default remains RNVP/NICE for speed.)
# ============================================================

def _rqs_params(
    params: torch.Tensor,
    num_bins: int,
    min_bin_width: float,
    min_bin_height: float,
    min_derivative: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # params: [..., (3*num_bins + 1)]
    # -> widths[K], heights[K], derivatives[K+1]
    widths, heights, derivatives = (
        params[..., :num_bins],
        params[..., num_bins:2 * num_bins],
        params[..., 2 * num_bins:],
    )
    widths = F.softmax(widths, dim=-1)
    heights = F.softmax(heights, dim=-1)

    widths = min_bin_width + (1.0 - min_bin_width * num_bins) * widths
    heights = min_bin_height + (1.0 - min_bin_height * num_bins) * heights
    derivatives = min_derivative + F.softplus(derivatives)
    return widths, heights, derivatives


def rational_quadratic_spline(
    inputs: torch.Tensor,
    widths: torch.Tensor,
    heights: torch.Tensor,
    derivatives: torch.Tensor,
    left: float,
    right: float,
    bottom: float,
    top: float,
    inverse: bool = False,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Vectorized RQS (Durkan et al.). Identity outside [left,right].
    inputs: [..., D]
    widths/heights: [..., D, K]
    derivatives:    [..., D, K+1]
    Returns: outputs, logabsdet
    """
    device = inputs.device
    K = widths.size(-1)

    # cumulative knots
    cumwidths = torch.cumsum(widths, dim=-1)
    cumheights = torch.cumsum(heights, dim=-1)

    cumwidths = F.pad(cumwidths, (1, 0), value=0.0)
    cumheights = F.pad(cumheights, (1, 0), value=0.0)

    cumwidths = (right - left) * cumwidths + left
    cumheights = (top - bottom) * cumheights + bottom

    # clamp inputs to avoid NaNs in boundary bins
    inside = (inputs >= left) & (inputs <= right)
    inputs_clamped = inputs.clamp(left, right)

    # find bin idx: sum(inputs >= knot)
    # shapes:
    # inputs_clamped: [..., D]
    # cumwidths:      [..., D, K+1]
    bin_idx = torch.sum(
        inputs_clamped.unsqueeze(-1) >= cumwidths[..., 1:], dim=-1
    ).clamp(min=0, max=K - 1)  # [..., D]

    def _gather(v: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        # v: [..., D, K] or [..., D, K+1], idx: [..., D]
        return torch.gather(v, dim=-1, index=idx.unsqueeze(-1)).squeeze(-1)

    input_cumwidths = _gather(cumwidths[..., :-1], bin_idx)
    input_bin_widths = _gather(widths, bin_idx)

    input_cumheights = _gather(cumheights[..., :-1], bin_idx)
    input_bin_heights = _gather(heights, bin_idx)

    delta = input_bin_heights / input_bin_widths
    d0 = _gather(derivatives[..., :-1], bin_idx)
    d1 = _gather(derivatives[..., 1:], bin_idx)

    if not inverse:
        theta = (inputs_clamped - input_cumwidths) / input_bin_widths
        theta = theta.clamp(eps, 1 - eps)

        numerator = input_bin_heights * (delta * theta * theta + d0 * theta * (1 - theta))
        denominator = delta + (d0 + d1 - 2 * delta) * theta * (1 - theta)
        outputs = input_cumheights + numerator / denominator

        derivative_numer = delta * delta * (d1 * theta * theta + 2 * delta * theta * (1 - theta) + d0 * (1 - theta) * (1 - theta))
        derivative_denom = denominator * denominator
        logabsdet = torch.log(derivative_numer.clamp_min(eps)) - torch.log(derivative_denom.clamp_min(eps))
    else:
        # invert: solve quadratic for theta
        y = inputs_clamped
        y_rel = y - input_cumheights
        y_rel = y_rel.clamp(eps, input_bin_heights - eps)

        a = (y_rel * (d0 + d1 - 2 * delta) - input_bin_heights * (d0 - delta))
        b = (input_bin_heights * d0 - y_rel * (d0 + d1 - 2 * delta))
        c = -delta * y_rel

        discriminant = b * b - 4 * a * c
        discriminant = discriminant.clamp_min(0.0)
        sqrt_disc = torch.sqrt(discriminant + eps)

        theta = (2 * c) / (-b - sqrt_disc + eps)
        theta = theta.clamp(eps, 1 - eps)

        outputs = input_cumwidths + theta * input_bin_widths

        denominator = delta + (d0 + d1 - 2 * delta) * theta * (1 - theta)
        derivative_numer = delta * delta * (d1 * theta * theta + 2 * delta * theta * (1 - theta) + d0 * (1 - theta) * (1 - theta))
        derivative_denom = denominator * denominator
        logabsdet = -(torch.log(derivative_numer.clamp_min(eps)) - torch.log(derivative_denom.clamp_min(eps)))

    # identity outside
    outputs = torch.where(inside, outputs, inputs)
    logabsdet = torch.where(inside, logabsdet, torch.zeros_like(logabsdet))
    return outputs, logabsdet.sum(dim=-1)


class SplineCoupling(nn.Module):
    """NSF-lite coupling on x2 conditioned on x1."""
    def __init__(
        self,
        d: int,
        k: int,
        hidden: int,
        even_odd: bool = False,
        num_bins: int = 8,
        bound: float = 3.0,
        min_bin_width: float = 1e-3,
        min_bin_height: float = 1e-3,
        min_derivative: float = 1e-3,
    ):
        super().__init__()
        self.d = int(d)
        self.k = int(k)
        self.even_odd = bool(even_odd)

        self.num_bins = int(num_bins)
        self.bound = float(bound)
        self.min_bin_width = float(min_bin_width)
        self.min_bin_height = float(min_bin_height)
        self.min_derivative = float(min_derivative)

        out_dim = (d - k) * (3 * self.num_bins + 1)
        self.net = nn.Sequential(
            nn.Linear(k, hidden),
            nn.LeakyReLU(0.01),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor, flip: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.even_odd:
            x1, x2 = _split_even_odd(x)
        else:
            x1, x2 = _split_half(x)

        if flip:
            x1, x2 = x2, x1

        B, D2 = x2.shape
        params = self.net(x1).view(B, D2, 3 * self.num_bins + 1)
        widths, heights, derivatives = _rqs_params(
            params, self.num_bins, self.min_bin_width, self.min_bin_height, self.min_derivative
        )

        z2, logdet = rational_quadratic_spline(
            x2,
            widths=widths,
            heights=heights,
            derivatives=derivatives,
            left=-self.bound, right=self.bound,
            bottom=-self.bound, top=self.bound,
            inverse=False,
        )
        z1 = x1

        if flip:
            z1, z2 = z2, z1

        z = _merge_even_odd(z1, z2, self.d) if self.even_odd else _merge_half(z1, z2)
        return z, logdet

    def inverse(self, z: torch.Tensor, flip: bool = False) -> torch.Tensor:
        if self.even_odd:
            z1, z2 = _split_even_odd(z)
        else:
            z1, z2 = _split_half(z)

        if flip:
            z1, z2 = z2, z1

        B, D2 = z2.shape
        params = self.net(z1).view(B, D2, 3 * self.num_bins + 1)
        widths, heights, derivatives = _rqs_params(
            params, self.num_bins, self.min_bin_width, self.min_bin_height, self.min_derivative
        )

        x2, _ = rational_quadratic_spline(
            z2,
            widths=widths,
            heights=heights,
            derivatives=derivatives,
            left=-self.bound, right=self.bound,
            bottom=-self.bound, top=self.bound,
            inverse=True,
        )
        x1 = z1

        if flip:
            x1, x2 = x2, x1

        x = _merge_even_odd(x1, x2, self.d) if self.even_odd else _merge_half(x1, x2)
        return x


class StackedFlow(nn.Module):
    def __init__(
        self,
        d: int,
        hidden: int,
        n_layers: int,
        flow: str = "RNVP",
        even_odd: bool = False,
        share_first: bool = False,
        spline_bins: int = 8,
        device: str = "cpu",
    ):
        super().__init__()
        self.d = int(d)
        self.n_layers = int(n_layers)
        self.even_odd = bool(even_odd)
        self.flips = [bool(i % 2) for i in range(self.n_layers)]

        k = (d // 2) if not even_odd else ((d + 1) // 2)

        flow = flow.upper()
        blocks = []
        for _ in range(self.n_layers):
            if flow == "NICE":
                blocks.append(NICE(d, k, hidden, even_odd=even_odd))
            elif flow == "RNVP":
                blocks.append(RealNVP(d, k, hidden, even_odd=even_odd))
            elif flow == "SPLINE":
                blocks.append(SplineCoupling(d, k, hidden, even_odd=even_odd, num_bins=spline_bins))
            else:
                raise ValueError('flow must be one of: "NICE", "RNVP", "SPLINE"')
        if share_first and len(blocks) > 1:
            blocks = [blocks[0]] * self.n_layers

        self.blocks = nn.ModuleList(blocks).to(device)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logdet = x.new_zeros((x.size(0),))
        for b, f in zip(self.blocks, self.flips):
            x, ld = b(x, flip=f)
            logdet = logdet + ld
        return x, logdet

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        for b, f in zip(reversed(self.blocks), reversed(self.flips)):
            z = b.inverse(z, flip=f)
        return z


# ============================================================
#         Continuous-time STR generator + lowrank experts
# ============================================================

class AlphaGate(nn.Module):
    """Scalar or state-dependent gate."""
    def __init__(self, d: int, mode: str = "scalar"):
        super().__init__()
        mode = mode.lower()
        self.mode = mode
        if mode == "scalar":
            self.logit = nn.Parameter(torch.zeros(()))
        else:
            self.w = nn.Parameter(torch.randn(d) / math.sqrt(d))
            self.b = nn.Parameter(torch.zeros(()))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if self.mode == "scalar":
            return torch.sigmoid(self.logit).expand(z.size(0), 1)
        return torch.sigmoid(z @ self.w + self.b).unsqueeze(-1)


class ConditionalLowRankExperts(nn.Module):
    """
    Cheap conditional operator on residual block:
      K_res(c) = sum_m softmax(g(c))_m * (U_m V_m^T)
    This is (1) cross-channel conditional Koopman (lightweight).
    """
    def __init__(self, d: int, r: int, n_experts: int, cond_dim: int):
        super().__init__()
        self.d = int(d)
        self.r = int(r)
        self.n_experts = int(n_experts)
        self.cond_dim = int(cond_dim)

        # experts: [M, d, r]
        self.U = nn.Parameter(torch.randn(self.n_experts, self.d, self.r) / math.sqrt(self.d))
        self.V = nn.Parameter(torch.randn(self.n_experts, self.d, self.r) / math.sqrt(self.d))

        self.router = nn.Sequential(
            nn.Linear(self.cond_dim, max(16, self.cond_dim)),
            nn.GELU(),
            nn.Linear(max(16, self.cond_dim), self.n_experts),
        )

    def forward(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # z: [B, d], cond: [B, cond_dim]
        w = F.softmax(self.router(cond), dim=-1)  # [B, M]
        # compute each expert lowrank: z @ V_m -> [B, r], then @ U_m^T -> [B, d]
        # vectorized over experts:
        #   zV: [B, M, r]
        zV = torch.einsum("bd,mdr->bmr", z, self.V)
        #   zVU: [B, M, d]
        zVU = torch.einsum("bmr,mdr->bmd", zV, self.U)
        # weighted sum over experts -> [B, d]
        return torch.einsum("bm,bmd->bd", w, zVU)


class SpectralLatentFilter(nn.Module):
    """
    (4) Spectral operator in latent space:
      z -> irfft( rfft(z) * H )
    H can be optionally conditioned (cheap amplitude modulation).
    """
    def __init__(self, d: int, cond_dim: int = 0, cond_rank: int = 16):
        super().__init__()
        self.d = int(d)
        self.cond_dim = int(cond_dim)

        nfreq = self.d // 2 + 1
        self.log_amp = nn.Parameter(torch.zeros(nfreq))  # base amplitude (real)

        if self.cond_dim > 0:
            # low-rank conditional amplitude delta: delta = A(c)B
            self.A = nn.Linear(self.cond_dim, cond_rank, bias=False)
            self.B = nn.Linear(cond_rank, nfreq, bias=False)
        else:
            self.A = None
            self.B = None

    def forward(self, z: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        # z: [B, d]
        Z = torch.fft.rfft(z, dim=-1)
        amp = torch.exp(self.log_amp).unsqueeze(0)  # [1, nfreq]

        if self.cond_dim > 0 and cond is not None:
            delta = self.B(self.A(cond))  # [B, nfreq]
            # keep it stable: small modulation
            amp = amp * (1.0 + 0.1 * torch.tanh(delta))

        Z = Z * amp.to(Z.dtype)
        out = torch.fft.irfft(Z, n=self.d, dim=-1)
        return out


class STRGeneratorCT(nn.Module):
    """
    (2) Continuous-time Koopman generator, closed-form exp for seasonal blocks:
      seasonal (pairs): exp(dt A) = exp(-gamma dt) * rotation(omega dt)
      trend:            exp(dt aT)
      resid(diag):      exp(-dt softplus(aR))  in (0,1)
    """
    def __init__(self, d: int, n_seasonal_pairs: int, trend_dim: int, trend_scale: float = 0.02):
        super().__init__()
        self.d = int(d)
        self.p = int(n_seasonal_pairs)
        self.dS = 2 * self.p
        self.dT = int(trend_dim)
        self.dR = self.d - self.dS - self.dT
        assert self.dR >= 0, "trend_dim too large given latent dim."

        self.trend_scale = float(trend_scale)

        # seasonal params
        if self.p > 0:
            self.omega = nn.Parameter(torch.randn(self.p) * 0.1)
            self.log_gamma = nn.Parameter(torch.full((self.p,), -3.0))  # gamma ~ exp(-3)=0.05
        else:
            self.register_buffer("omega", torch.zeros(0))
            self.register_buffer("log_gamma", torch.zeros(0))

        # trend generator diag (bounded)
        if self.dT > 0:
            self.trend_raw = nn.Parameter(torch.zeros(self.dT))
        else:
            self.register_buffer("trend_raw", torch.zeros(0))

        # residual generator diag stable negative
        if self.dR > 0:
            self.resid_raw = nn.Parameter(torch.zeros(self.dR))
        else:
            self.register_buffer("resid_raw", torch.zeros(0))

    def forward(self, z: torch.Tensor, dt: Union[float, torch.Tensor] = 1.0) -> torch.Tensor:
        # z: [B, d]
        if isinstance(dt, float) or isinstance(dt, int):
            dt_t = z.new_full((z.size(0), 1), float(dt))
        else:
            # dt: [B] or [B,1]
            dt_t = dt.reshape(-1, 1).to(z.dtype).to(z.device)

        out = []

        # seasonal
        if self.p > 0:
            zs = z[:, : self.dS].view(z.size(0), self.p, 2)
            omega = self.omega.view(1, self.p, 1)
            gamma = torch.exp(self.log_gamma).view(1, self.p, 1)

            ang = omega * dt_t.view(-1, 1, 1)
            decay = torch.exp(-gamma * dt_t.view(-1, 1, 1))

            c = torch.cos(ang)
            s = torch.sin(ang)

            x = zs[..., 0:1]
            y = zs[..., 1:2]
            x_new = decay * (c * x - s * y)
            y_new = decay * (s * x + c * y)
            out.append(torch.cat([x_new, y_new], dim=-1).reshape(z.size(0), self.dS))

        # trend
        if self.dT > 0:
            aT = self.trend_scale * torch.tanh(self.trend_raw)  # bounded generator
            scaleT = torch.exp(dt_t * aT.view(1, -1))
            zt = z[:, self.dS : self.dS + self.dT] * scaleT
            out.append(zt)

        # residual diag stable
        if self.dR > 0:
            aR = -F.softplus(self.resid_raw)  # negative
            scaleR = torch.exp(dt_t * aR.view(1, -1))  # (0,1]
            zr = z[:, self.dS + self.dT :] * scaleR
            out.append(zr)

        return torch.cat(out, dim=-1)

    def losses(self, w_season: float = 0.0, w_trend: float = 0.0) -> Dict[str, torch.Tensor]:
        reg: Dict[str, torch.Tensor] = {}
        if w_season > 0 and self.p > 0:
            # encourage small damping (gamma) but not negative
            reg["season_damp"] = w_season * torch.exp(self.log_gamma).mean()
        if w_trend > 0 and self.dT > 0:
            aT = self.trend_scale * torch.tanh(self.trend_raw)
            reg["trend"] = w_trend * aT.pow(2).mean()
        return reg


# ============================================================
#                     Outputs + Model
# ============================================================

@dataclass
class ForecastOut:
    mu: torch.Tensor                 # [B, H, C]
    extra: Optional[Dict[str, torch.Tensor]] = None


class eSIKAE_XT5Fast(nn.Module):
    """
    Upgraded eSIKAE core with 1-2-3-4-5.

    Drop-in vector usage (legacy style):
      x: [B, L]
      x_next, z, z_next = model(x)

    Fast multivariate usage (cross-channel conditioning):
      x_context: [B, L, C]
      pred = model.forecast(x_context, pred_len=H)  # [B, H, C]

    Optional training helper:
      loss, out = model.loss_forecast(x_context, y_future, pred_len=H, ...)
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        n_layers_encoder: int = 4,
        rank: int = 16,
        residual_gate: str = "scalar",        # "scalar" or "state"
        share_coup: bool = True,
        even_odd: bool = False,
        flow: str = "RNVP",                   # "RNVP", "NICE", "SPLINE"
        device: str = "cpu",
        # STR generator splits
        n_seasonal_pairs: int = 0,
        trend_dim: int = 0,
        trend_scale: float = 0.02,
        # (1) conditional operator (cheap)
        cond_dim: int = 0,                    # 0 disables conditioning
        n_experts: int = 4,
        # (4) spectral latent filter
        use_spectral: bool = True,
        spectral_cond_rank: int = 16,
        # Spline flow settings (only if flow="SPLINE")
        spline_bins: int = 8,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.latent_dim = int(input_dim)
        self.device_str = str(device)

        self.n_seasonal_pairs = int(n_seasonal_pairs)
        self.trend_dim = int(trend_dim)
        self.rank = int(rank)

        # (3) Flow (default RNVP for speed)
        self.flow = StackedFlow(
            d=self.latent_dim,
            hidden=int(hidden_dim),
            n_layers=int(n_layers_encoder),
            flow=str(flow),
            even_odd=bool(even_odd),
            share_first=bool(share_coup),
            spline_bins=int(spline_bins),
            device=self.device_str,
        )

        # (2) Continuous-time STR generator
        self.gen = STRGeneratorCT(
            d=self.latent_dim,
            n_seasonal_pairs=self.n_seasonal_pairs,
            trend_dim=self.trend_dim,
            trend_scale=float(trend_scale),
        )

        # residual block dims (where we apply lowrank experts)
        self.dS = 2 * self.n_seasonal_pairs
        self.dT = self.trend_dim
        self.dR = self.latent_dim - self.dS - self.dT

        # residual gate on lowrank correction (keeps same logic)
        self.gate = AlphaGate(self.dR if self.dR > 0 else 1, mode=residual_gate)

        # (1) conditional lowrank experts (only on residual block)
        self.cond_dim = int(cond_dim)
        if self.dR > 0 and self.rank > 0 and self.cond_dim > 0:
            self.lowrank = ConditionalLowRankExperts(self.dR, self.rank, int(n_experts), self.cond_dim)
            self.cond_encoder = nn.Sequential(
                nn.Linear(self.cond_dim, max(16, self.cond_dim)),
                nn.GELU(),
                nn.Linear(max(16, self.cond_dim), self.cond_dim),
            )
        elif self.dR > 0 and self.rank > 0:
            # unconditional lowrank (fast)
            self.U = nn.Parameter(torch.randn(self.dR, self.rank) / math.sqrt(self.dR))
            self.V = nn.Parameter(torch.randn(self.dR, self.rank) / math.sqrt(self.dR))
            self.lowrank = None
            self.cond_encoder = None
        else:
            self.lowrank = None
            self.cond_encoder = None
            self.register_buffer("U", torch.zeros(self.dR, 0))
            self.register_buffer("V", torch.zeros(self.dR, 0))

        # (4) Spectral filter on full latent
        self.use_spectral = bool(use_spectral)
        if self.use_spectral:
            self.spec = SpectralLatentFilter(self.latent_dim, cond_dim=self.cond_dim, cond_rank=int(spectral_cond_rank))
        else:
            self.spec = None

        self.to(self.device_str)

    # --------------------
    # vector encode/decode
    # --------------------
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z, _ = self.flow(x)
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.flow.inverse(z)

    # --------------------
    # one step latent (CT)
    # --------------------
    def step_latent(
        self,
        z: torch.Tensor,
        dt: Union[float, torch.Tensor] = 1.0,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # base CT generator update
        z_next = self.gen(z, dt=dt)

        # lowrank residual correction on residual slice only
        if self.dR > 0 and self.rank > 0:
            zr = z_next[:, self.dS + self.dT :]
            alpha = self.gate(zr)  # [B,1]

            if self.cond_dim > 0 and cond is not None and self.lowrank is not None:
                c = self.cond_encoder(cond)  # [B,cond_dim]
                lr = self.lowrank(zr, c)
            else:
                # unconditional lowrank: zr @ (U V^T)^T = (zr @ V) @ U^T
                lr = (zr @ self.V) @ self.U.t()

            zr = (1.0 - alpha) * zr + alpha * lr
            z_next = torch.cat([z_next[:, : self.dS + self.dT], zr], dim=-1)

        # spectral filter (linear, fast on seq_len)
        if self.use_spectral and self.spec is not None:
            z_next = self.spec(z_next, cond=cond)

        return z_next

    # legacy forward: x is [B,L]
    def forward(self, x: torch.Tensor, dt: Union[float, torch.Tensor] = 1.0, cond: Optional[torch.Tensor] = None):
        z = self.encode(x)
        z_next = self.step_latent(z, dt=dt, cond=cond)
        x_next = self.decode(z_next)
        return x_next, z, z_next

    # --------------------
    # (4) stability reg (optional)
    # --------------------
    @torch.no_grad()
    def stability_loss(self, rho0: float = 1.0, n_power_iters: int = 4) -> torch.Tensor:
        """
        (4) Spectral norm regularizer approximation on the *linearized* operator.
        Uses random power iteration with implicit multiply.
        """
        d = self.latent_dim
        v = torch.randn(d, device=next(self.parameters()).device)
        v = v / (v.norm() + 1e-9)

        # implicit multiply: apply one-step operator to a single vector by batching
        def linmul(vec: torch.Tensor) -> torch.Tensor:
            zz = vec.view(1, -1)
            zz2 = self.gen(zz, dt=1.0)
            # unconditional path for stability estimate (no cond)
            if self.dR > 0 and self.rank > 0 and hasattr(self, "U") and self.U.numel() > 0:
                zr = zz2[:, self.dS + self.dT :]
                # scalar gate only; if state-gate, this is still a valid "typical" estimate
                alpha = torch.sigmoid(self.gate.logit) if hasattr(self.gate, "logit") else zr.new_tensor(0.5)
                lr = (zr @ self.V) @ self.U.t()
                zr = (1.0 - alpha) * zr + alpha * lr
                zz2 = torch.cat([zz2[:, : self.dS + self.dT], zr], dim=-1)

            if self.use_spectral and self.spec is not None:
                zz2 = self.spec(zz2, cond=None)
            return zz2.view(-1)

        for _ in range(int(n_power_iters)):
            v = linmul(v)
            v = v / (v.norm() + 1e-9)

        sigma = linmul(v).norm()
        excess = torch.clamp(sigma - float(rho0), min=0.0)
        return excess * excess

    # --------------------
    # multivariate convenience (1) + (5)
    # --------------------
    def _context_to_cond(self, x_context: torch.Tensor) -> Optional[torch.Tensor]:
        # x_context: [B,L,C] -> cond: [B,cond_dim]
        if self.cond_dim <= 0:
            return None
        # cheap summary: mean over time, then MLP outside or inside
        # Here: just mean over time -> linear projection by small net in loss/forecast caller if needed
        B, L, C = x_context.shape
        feat = x_context.mean(dim=1)  # [B,C]
        if feat.size(-1) == self.cond_dim:
            return feat
        # lightweight projection to cond_dim
        proj = getattr(self, "_cond_proj", None)
        if proj is None:
            self._cond_proj = nn.Linear(feat.size(-1), self.cond_dim).to(feat.device)
            proj = self._cond_proj
        return proj(feat)

    @torch.no_grad()
    def forecast(
        self,
        x_context: torch.Tensor,  # [B,L,C]
        pred_len: int,
        dt: Union[float, torch.Tensor] = 1.0,
    ) -> torch.Tensor:
        """
        Fast forecast using vector rollout on each channel window (like your training code),
        but with optional cross-channel conditioning.
        Returns: [B, pred_len, C]
        """
        B, L, C = x_context.shape
        steps = int(math.ceil(pred_len / L))
        condB = self._context_to_cond(x_context)  # [B,cond_dim] or None

        # flatten per-channel windows: [B*C, L]
        x_flat = x_context.permute(0, 2, 1).reshape(B * C, L)
        if condB is not None:
            cond = condB.repeat_interleave(C, dim=0)  # [B*C, cond_dim]
        else:
            cond = None

        z = self.encode(x_flat)
        zs = []
        for _ in range(steps):
            z = self.step_latent(z, dt=dt, cond=cond)
            zs.append(z)

        z_stack = torch.stack(zs, dim=1).reshape(B * C * steps, -1)
        xw = self.decode(z_stack)  # [B*C*steps, L]
        pred = xw.reshape(B, C, steps * L)[:, :, :pred_len].permute(0, 2, 1)  # [B,H,C]
        return pred

    def loss_forecast(
        self,
        x_context: torch.Tensor,   # [B,L,C]
        y_future: torch.Tensor,    # [B,H,C]  (already sliced to pred_len)
        pred_len: int,
        # (5) multi-horizon + freq loss controls
        w_mh: float = 1.0,
        w_freq: float = 0.0,
        # (2) irregular sampling support: dt can be float or [B] or [B,1]
        dt: Union[float, torch.Tensor] = 1.0,
        # (4) add stability regularizer cheaply
        w_stab: float = 0.0,
        rho0: float = 1.05,
    ) -> Tuple[torch.Tensor, ForecastOut]:
        """
        Returns:
          loss, ForecastOut(mu=pred, extra=dict)
        """
        pred = self.forecast(x_context, pred_len=pred_len, dt=dt)

        # multi-horizon: use all horizons by default (already is full pred)
        mse = F.mse_loss(pred, y_future)
        loss = w_mh * mse

        extra: Dict[str, torch.Tensor] = {"mse": mse.detach()}

        # frequency loss (magnitude) - cheap & often helps periodic datasets
        if w_freq > 0:
            P = torch.fft.rfft(pred, dim=1)
            T = torch.fft.rfft(y_future, dim=1)
            freq = F.mse_loss(P.abs(), T.abs())
            loss = loss + w_freq * freq
            extra["freq"] = freq.detach()

        # generator regs
        regs = self.gen.losses(w_season=0.0, w_trend=0.0)
        if regs:
            for k, v in regs.items():
                extra[k] = v.detach()
                loss = loss + v

        if w_stab > 0:
            stab = self.stability_loss(rho0=float(rho0), n_power_iters=4)
            loss = loss + w_stab * stab
            extra["stab"] = stab.detach()

        return loss, ForecastOut(mu=pred, extra=extra)


# ============================================================
# quick sanity
# ============================================================
if __name__ == "__main__":
    torch.manual_seed(0)
    B, L, C, H = 4, 48, 7, 96

    m = eSIKAE_XT5Fast(
        input_dim=L,
        hidden_dim=128,
        n_layers_encoder=4,
        rank=16,
        residual_gate="scalar",
        flow="RNVP",
        n_seasonal_pairs=2,
        trend_dim=8,
        cond_dim=16,          # enable conditioning (optional)
        use_spectral=True,
    )

    x_ctx = torch.randn(B, L, C)
    y = torch.randn(B, H, C)

    # multivariate forecast
    pred = m.forecast(x_ctx, pred_len=H)
    print("pred:", pred.shape)

    # vector forward (legacy)
    x_flat = x_ctx[:, 0, :]  # wrong shape on purpose? -> should be [B, L]
    # correct:
    x_vec = x_ctx[:, :, 0]   # [B,L]
    out = m(x_vec)
    print("forward shapes:", out[0].shape, out[1].shape, out[2].shape)

    # loss helper
    loss, fo = m.loss_forecast(x_ctx, y, pred_len=H, w_freq=0.1, w_stab=0.0)
    print("loss:", float(loss), "extra keys:", list(fo.extra.keys()) if fo.extra else None)
