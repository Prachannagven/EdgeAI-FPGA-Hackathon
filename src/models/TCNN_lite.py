"""
TCNN_lite.py – Temporal Convolutional Neural Network (lite) for multi-horizon
household power forecasting.

Input data (1-minute resolution):
    Timestamp, Global_active_power, Global_reactive_power, Voltage,
    Global_intensity, Sub_metering_1, Sub_metering_2,
    Sub_metering_3, Sub_metering_remainder

Prediction targets (Global_active_power ahead):
    ┌──────────────┬──────────────┐
    │ Horizon name │ Steps ahead  │
    ├──────────────┼──────────────┤
    │ 5-min        │  5           │
    │ 30-min       │  30          │
    │ 1-hour       │  60          │
    │ 6-hour       │  360         │
    │ 12-hour      │  720         │
    │ 1-day        │  1440        │
    └──────────────┴──────────────┘

Architecture (v2)
-----------------
1. TCN Backbone  : stack of dilated causal Conv1d residual blocks
                   Input is augmented to 3 channels: [power, Δpower, Δ²power]
                   so the model sees explicit momentum without extra features.
2. MultiScalePool: pools TCN output at 5 temporal scales
                   [global mean | last-1 | mean last-5 | mean last-30 | mean last-60]
                   This gives each horizon its own recency signal instead of a
                   single global average that drowns short-range information.
3. Fourier Head  : top-K amplitude spectrum → scale-invariant periodic features
4. Shortcut      : [current_value | last_delta] appended directly to fusion —
                   a cheap "persistence" signal the model can always access.
5. Fusion FNN    : [MultiScalePool | Fourier | time_feats | power_stats | shortcut]
                   → shared trunk → per-horizon projection heads
                   Separate heads let each horizon gradient flow independently.

power_stats are passed in externally (computed from a rolling history buffer
before calling the model) so the model's own seq_len does not need to reach
back a full week/month.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Building blocks ───────────────────────────────────────────────────────────


class CausalConv1d(nn.Module):
    """
    Left-padding causal convolution: output at position t only depends on
    positions ≤ t, so no future leakage.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
    ):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=self.pad,
            dilation=dilation,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        # Remove the right-side padding that Conv1d adds to satisfy 'padding'
        return out[:, :, : -self.pad] if self.pad > 0 else out


class TCNBlock(nn.Module):
    """
    One temporal residual block:
        CausalConv → LayerNorm → GELU → Dropout
        CausalConv → LayerNorm → GELU → Dropout
        + residual projection (1×1 conv if channel dims differ)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size, dilation)
        self.norm1 = nn.LayerNorm(out_channels)
        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size, dilation)
        self.norm2 = nn.LayerNorm(out_channels)
        self.drop = nn.Dropout(dropout)
        self.act = nn.GELU()
        self.skip = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : (B, C_in, T)
        res = self.skip(x)

        h = self.conv1(x)
        # LayerNorm expects (B, T, C)
        h = self.norm1(h.permute(0, 2, 1)).permute(0, 2, 1)
        h = self.act(h)
        h = self.drop(h)

        h = self.conv2(h)
        h = self.norm2(h.permute(0, 2, 1)).permute(0, 2, 1)
        h = self.act(h)
        h = self.drop(h)

        return h + res  # (B, C_out, T)


class TCNBackbone(nn.Module):
    """
    Stack of TCNBlocks with exponentially increasing dilation:
        block_0 : dilation=1
        block_1 : dilation=2
        block_2 : dilation=4
        …
    Receptive field ≈ 2 * (2^num_blocks − 1) * (kernel_size − 1) + 1
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_blocks: int = 4,
        kernel_size: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        blocks = []
        for i in range(num_blocks):
            blocks.append(
                TCNBlock(
                    in_channels if i == 0 else hidden_channels,
                    hidden_channels,
                    kernel_size,
                    dilation=2**i,
                    dropout=dropout,
                )
            )
        self.net = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : (B, C, T)  →  (B, hidden, T)
        return self.net(x)


class MultiScalePool(nn.Module):
    """
    Pools the TCN output at multiple temporal scales by concatenating:
        • global mean          (B, hidden)      — long-range context
        • last 5 steps flat    (B, hidden * 5)  — exact recent trajectory,
                                                  not averaged, so each head
                                                  can see the step-by-step
                                                  pattern of recent activity
        • mean of last 30 steps (B, hidden)     — 30-min recency
        • mean of last 60 steps (B, hidden)     — 1-hour recency

    Output shape: (B, hidden * (1 + 5 + 1 + 1))  =  (B, hidden * 8)
    """

    LAST_STEPS = 5          # individual (non-averaged) recent steps to emit
    MEAN_WINDOWS = [30, 60] # windows that are averaged (30-min, 1-hour)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, hidden, T)
        T = x.shape[-1]

        # 1. Global mean
        parts = [x.mean(dim=-1)]                             # (B, hidden)

        # 2. Last LAST_STEPS steps, flattened — keeps the step-by-step trajectory
        k = min(self.LAST_STEPS, T)
        last_k = x[:, :, -k:]                               # (B, hidden, k)
        if k < self.LAST_STEPS:
            # pad on the left with zeros if seq shorter than LAST_STEPS
            pad = torch.zeros(
                last_k.shape[0], last_k.shape[1],
                self.LAST_STEPS - k,
                device=x.device, dtype=x.dtype,
            )
            last_k = torch.cat([pad, last_k], dim=-1)        # (B, hidden, LAST_STEPS)
        parts.append(last_k.flatten(1))                      # (B, hidden * LAST_STEPS)

        # 3. Averaged windows for 30-min / 1-hour recency
        for w in self.MEAN_WINDOWS:
            w_eff = min(w, T)
            parts.append(x[:, :, -w_eff:].mean(dim=-1))     # (B, hidden)

        return torch.cat(parts, dim=-1)
        # total: hidden * (1 + LAST_STEPS + len(MEAN_WINDOWS))
        #      = hidden * (1 + 5 + 2) = hidden * 8


class FourierFeatureExtractor(nn.Module):
    """
    Extracts the top-K frequency amplitudes from the last `fourier_len`
    time steps of a single channel (default: channel 0 = Global_active_power).

    The amplitudes are divided by the DC component so the feature is
    scale-invariant (relative harmonic energy).

    Output shape: (B, top_k)
    """

    def __init__(
        self,
        fourier_len: int = 256,
        top_k: int = 16,
        target_channel: int = 0,
    ):
        super().__init__()
        self.fourier_len = fourier_len
        self.top_k = top_k
        self.target_channel = target_channel

    @torch.compiler.disable  # rfft produces complex tensors; TorchInductor
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # can't codegen them → opt-out
        # x : (B, C, T)
        seg = x[:, self.target_channel, -self.fourier_len :]  # (B, L)
        spec = torch.fft.rfft(seg, dim=-1)  # (B, L//2+1)
        amp = spec.abs()  # (B, L//2+1)
        topk, _ = torch.topk(amp, self.top_k, dim=-1)  # (B, K)
        dc = amp[:, :1].clamp(min=1e-6)
        return topk / dc  # (B, K)


# ── Main model ────────────────────────────────────────────────────────────────


class TCNN_lite(nn.Module):
    """
    Multi-horizon household power forecasting model (v2).

    Forward signature
    -----------------
    x          : Tensor (B, T, F)
                 Past window of F sensor features, **normalised**.
                 F=1 by default: [Global_active_power] only.

    time_feats  : Tensor (B, 6)
                  Cyclical time encoding at the *current* (last) time step.

    power_stats : Tensor (B, 4)
                  Rolling power averages [avg_hr, avg_day, avg_week, avg_month].

    Returns
    -------
    out : Tensor (B, 6)  normalised predictions for six horizons.

    Key v2 improvements
    -------------------
    • 3-channel TCN input: [power, Δpower, Δ²power] — explicit momentum
    • MultiScalePool: 5 temporal scales instead of global mean only
    • Shortcut features: [current_val, last_delta] always visible to FNN
    • Per-horizon output heads: independent gradient flow per horizon
    """

    HORIZONS = [5, 30, 60, 360, 720, 1440]
    HORIZON_NAMES = ["5-min", "30-min", "1-hour", "6-hour", "12-hour", "1-day"]

    def __init__(
        self,
        n_features: int = 1,  # external interface: only Global_active_power fed in
        seq_len: int = 1440,
        hidden_channels: int = 32,
        num_tcn_blocks: int = 8,
        kernel_size: int = 3,
        fourier_len: int = 256,
        top_k_fourier: int = 16,
        n_time_feats: int = 6,
        n_power_stats: int = 4,
        fnn_hidden: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.n_features = n_features
        self.n_power_stats = n_power_stats
        self._init_kwargs = dict(
            n_features=n_features,
            seq_len=seq_len,
            hidden_channels=hidden_channels,
            num_tcn_blocks=num_tcn_blocks,
            kernel_size=kernel_size,
            fourier_len=fourier_len,
            top_k_fourier=top_k_fourier,
            n_time_feats=n_time_feats,
            n_power_stats=n_power_stats,
            fnn_hidden=fnn_hidden,
            dropout=dropout,
        )

        # ── 1. TCN backbone ───────────────────────────────────────────────────
        # Input is augmented to n_features + 2 channels: [power, Δ, Δ²]
        # Deltas are computed in forward() so the dataset interface stays as (T,1).
        tcn_in = n_features + 2
        self.tcn = TCNBackbone(
            in_channels=tcn_in,
            hidden_channels=hidden_channels,
            num_blocks=num_tcn_blocks,
            kernel_size=kernel_size,
            dropout=dropout,
        )

        # ── 2. Multi-scale pool ───────────────────────────────────────────────
        self.ms_pool = MultiScalePool()
        # hidden * (1 global_mean + LAST_STEPS individual + len(MEAN_WINDOWS) averaged)
        n_pool_out = 1 + MultiScalePool.LAST_STEPS + len(MultiScalePool.MEAN_WINDOWS)  # 8
        tcn_pool_dim = hidden_channels * n_pool_out

        # ── 3. Fourier feature extractor ──────────────────────────────────────
        self.fourier = FourierFeatureExtractor(
            fourier_len=min(fourier_len, seq_len),
            top_k=top_k_fourier,
            target_channel=0,
        )

        # ── 4. Shortcut: [current_val, last_delta] ────────────────────────────
        n_shortcut = 2

        # ── 5. Shared FNN trunk → per-horizon heads ───────────────────────────
        fnn_in = tcn_pool_dim + top_k_fourier + n_time_feats + n_power_stats + n_shortcut
        trunk_out = fnn_hidden // 2

        self.trunk = nn.Sequential(
            nn.Linear(fnn_in, fnn_hidden),
            nn.LayerNorm(fnn_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fnn_hidden, trunk_out),
            nn.LayerNorm(trunk_out),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Per-horizon 2-layer heads: each horizon learns its own projection
        # from the shared trunk features → independent gradient flow.
        # head_dim is kept small to limit extra parameters (~2k per horizon).
        head_dim = max(16, trunk_out // 4)
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(trunk_out, head_dim),
                nn.LayerNorm(head_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(head_dim, 1),
            )
            for _ in self.HORIZONS
        ])

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(
        self,
        x: torch.Tensor,       # (B, T, F)  F=1
        time_feats: torch.Tensor,   # (B, 6)
        power_stats: torch.Tensor,  # (B, 4)
    ) -> torch.Tensor:  # (B, 6)

        # Conv1d wants (B, C, T)
        x_t = x.permute(0, 2, 1)  # (B, 1, T)

        # ── Augment input with momentum channels ──────────────────────────────
        # delta1[t] = x[t] - x[t-1];  pad left with 0 to keep length T
        delta1 = F.pad(torch.diff(x_t, dim=-1), (1, 0))  # (B, 1, T)
        delta2 = F.pad(torch.diff(delta1, dim=-1), (1, 0))  # (B, 1, T)
        x_aug = torch.cat([x_t, delta1, delta2], dim=1)  # (B, 3, T)

        # ── TCN → multi-scale pool ────────────────────────────────────────────
        tcn_out = self.tcn(x_aug)               # (B, hidden, T)
        tcn_feat = self.ms_pool(tcn_out)         # (B, hidden*5)

        # ── Fourier features ──────────────────────────────────────────────────
        fourier_feat = self.fourier(x_t)         # (B, top_k)

        # ── Shortcut: current value + last delta ──────────────────────────────
        shortcut = torch.cat([
            x_t[:, 0, -1:],    # (B, 1) current power
            delta1[:, 0, -1:], # (B, 1) last Δ
        ], dim=-1)             # (B, 2)

        # ── Fuse and predict ──────────────────────────────────────────────────
        fused  = torch.cat([tcn_feat, fourier_feat, time_feats, power_stats, shortcut], dim=-1)
        trunk  = self.trunk(fused)               # (B, trunk_out)
        output = torch.cat([h(trunk) for h in self.heads], dim=-1)  # (B, 6)
        return output

    # ── Utilities ─────────────────────────────────────────────────────────────

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def receptive_field(self, kernel_size: int | None = None) -> int:
        """Approximate TCN receptive field (causal side only).

        Each TCNBlock has two causal convolutions at the same dilation,
        so each block contributes 2*(k-1)*dilation to the receptive field.
        """
        k = kernel_size or 3
        nb = len(self.tcn.net)
        return sum(2 * (k - 1) * (2**i) for i in range(nb)) + 1

    def get_config(self) -> dict:
        """Return the full set of constructor kwargs needed to rebuild this model."""
        return dict(self._init_kwargs)

    @classmethod
    def from_config(cls, config: dict) -> "TCNN_lite":
        """
        Rebuild a TCNN_lite from a plain dict (e.g. loaded from config.json).
        Unknown keys are silently ignored so old checkpoints stay loadable.
        """
        valid_keys = {
            "n_features",
            "seq_len",
            "hidden_channels",
            "num_tcn_blocks",
            "kernel_size",
            "fourier_len",
            "top_k_fourier",
            "n_time_feats",
            "n_power_stats",
            "fnn_hidden",
            "dropout",
        }
        return cls(**{k: v for k, v in config.items() if k in valid_keys})

    def __repr__(self) -> str:
        return (
            f"TCNN_lite("
            f"params={self.count_parameters():,}, "
            f"horizons={self.HORIZON_NAMES}, "
            f"receptive_field≈{self.receptive_field()})"
        )

