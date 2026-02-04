# ms2o_lite_dyngate.py
# ------------------------------------------------------------
# MS2O-LiteDynGate: stable diagonal operator bank + dynamic gating
# ------------------------------------------------------------

from __future__ import annotations

import torch
import torch.nn as nn


class DiagStableOpMixture(nn.Module):
    """
    Bank of M diagonal stable operators:
      A_m = diag(a_m), elementwise constrained to |a_mk| < max_norm.

    Returns diagonal coefficients a with shape [M, K].
    """
    def __init__(self, latent_dim: int, num_ops: int = 3, max_norm: float = 0.98):
        super().__init__()
        self.K = int(latent_dim)
        self.M = int(num_ops)
        self.max_norm = float(max_norm)
        self.diag_raw = nn.Parameter(0.01 * torch.randn(self.M, self.K))

    def diag(self) -> torch.Tensor:
        # shape: [M, K], each entry in (-max_norm, max_norm)
        return self.max_norm * torch.tanh(self.diag_raw)


class MS2O_LiteDynGate(nn.Module):
    """
    MS2O-Lite with dynamic latent-conditioned gating during rollout.

    Inputs:
      x: [B, L, C]  (L = seq_len, C = enc_in)
    Outputs:
      yhat: [B, H, C] (H=pred_len)

    Mechanism:
      z0 = Enc(x) per-channel latent state [B, C, K]
      For each t=1..H:
        g_t = softmax(Gate(summary(z_t)))          (either global or per-channel)
        a_eff = sum_m g_t[m] * a_bank[m]          (diagonal mixture)
        z_{t+1} = z_t * a_eff                     (elementwise in K)
        y_res = Dec(z_{t+1})                      (per-channel residual)
        y = last_value + y_res
    """
    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        enc_in: int,
        latent_dim: int = 16,
        num_ops: int = 3,
        max_norm: float = 0.98,
        gate_hidden: int = 64,
        gate_use_abs: bool = True,
        gate_smooth_alpha: float = 1.0,   # 1.0 => no smoothing; <1 => smoother g_t
        gate_temperature: float = 1.0,    # >1 softer, <1 sharper
        per_channel_gate: bool = False,   # True => gate per channel (more params)
    ):
        super().__init__()
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.enc_in = int(enc_in)
        self.K = int(latent_dim)
        self.M = int(num_ops)

        self.gate_use_abs = bool(gate_use_abs)
        self.gate_smooth_alpha = float(gate_smooth_alpha)
        self.gate_temperature = float(gate_temperature)
        self.per_channel_gate = bool(per_channel_gate)

        # Encodes each channel's length-L history into K-dim latent
        self.enc = nn.Linear(self.seq_len, self.K)

        # Stable diagonal operator bank
        self.ops = DiagStableOpMixture(self.K, self.M, max_norm=max_norm)

        # Decodes latent -> residual per channel (scalar)
        self.dec = nn.Linear(self.K, 1)

        gate_in = (2 * self.K) if self.gate_use_abs else self.K

        # Gate MLP (works for both [B,gate_in] and [B,C,gate_in] because Linear is last-dim)
        self.gate_mlp = nn.Sequential(
            nn.LayerNorm(gate_in),
            nn.Linear(gate_in, int(gate_hidden)),
            nn.GELU(),
            nn.Linear(int(gate_hidden), self.M),
        )

    @staticmethod
    def _summary_global(z: torch.Tensor, use_abs: bool) -> torch.Tensor:
        """
        z: [B, C, K] -> [B, K] or [B, 2K]
        """
        z_mean = z.mean(dim=1)  # [B, K]
        if not use_abs:
            return z_mean
        z_abs = z.abs().mean(dim=1)  # [B, K]
        return torch.cat([z_mean, z_abs], dim=-1)  # [B, 2K]

    @staticmethod
    def _summary_per_channel(z: torch.Tensor, use_abs: bool) -> torch.Tensor:
        """
        z: [B, C, K] -> [B, C, K] or [B, C, 2K]
        """
        if not use_abs:
            return z
        return torch.cat([z, z.abs()], dim=-1)  # [B, C, 2K]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, L, C]
        return: [B, H, C]
        """
        B, L, C = x.shape
        if L != self.seq_len or C != self.enc_in:
            raise ValueError(f"Expected x shape [B,{self.seq_len},{self.enc_in}], got {tuple(x.shape)}")

        # Encode -> z0 per channel
        x_v = x.permute(0, 2, 1)  # [B, C, L]
        z = self.enc(x_v)         # [B, C, K]

        # Add level skip connection (helps match scale)
        last0 = x[:, -1:, :].expand(B, self.pred_len, C)

        a_bank = self.ops.diag()  # [M, K]
        g_prev = None

        outs = []
        for _ in range(self.pred_len):
            temp = max(1e-6, self.gate_temperature)

            if self.per_channel_gate:
                s = self._summary_per_channel(z, self.gate_use_abs)  # [B, C, gate_in]
                logits = self.gate_mlp(s)  # [B, C, M]
                g_new = torch.softmax(logits / temp, dim=-1)  # [B, C, M]

                if g_prev is None or self.gate_smooth_alpha >= 0.999999:
                    g = g_new
                else:
                    a = self.gate_smooth_alpha
                    g = a * g_new + (1.0 - a) * g_prev
                g_prev = g.detach()

                # a_eff[b,c,k] = sum_m g[b,c,m] * a_bank[m,k]
                a_eff = torch.einsum("bcm,mk->bck", g, a_bank)  # [B, C, K]
                z = z * a_eff

            else:
                s = self._summary_global(z, self.gate_use_abs)  # [B, gate_in]
                logits = self.gate_mlp(s)  # [B, M]
                g_new = torch.softmax(logits / temp, dim=-1)  # [B, M]

                if g_prev is None or self.gate_smooth_alpha >= 0.999999:
                    g = g_new
                else:
                    a = self.gate_smooth_alpha
                    g = a * g_new + (1.0 - a) * g_prev
                g_prev = g.detach()

                # a_eff[b,k] = sum_m g[b,m] * a_bank[m,k]
                a_eff = torch.einsum("bm,mk->bk", g, a_bank)  # [B, K]
                z = z * a_eff.view(B, 1, self.K)

            # Decode residual and append
            y_res = self.dec(z).permute(0, 2, 1)  # [B, 1, C]
            outs.append(y_res)

        y_res_all = torch.cat(outs, dim=1)  # [B, H, C]
        return last0 + y_res_all


def build_ms2o_lite_dyngate(
    seq_len: int,
    pred_len: int,
    enc_in: int,
    **kwargs,
) -> MS2O_LiteDynGate:
    """
    Convenience factory.
    """
    return MS2O_LiteDynGate(seq_len=seq_len, pred_len=pred_len, enc_in=enc_in, **kwargs)
