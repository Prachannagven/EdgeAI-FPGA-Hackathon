"""
tcn_aug.py – Hybrid TCN + Tree ensemble for household power forecasting.

Architecture
------------
LightTCN (neural branch):
    seq_len=50, 3 TCNBlocks (dil 1,2,4), hidden=16 channels, kernel=3
    Receptive field ≈ 29 steps (29 min)
    Augmented 3-channel input: [power, Δ, Δ²]
    MultiScalePool (tuned for T=50) → shared trunk → repr_64
    Forward returns (pred_6, repr_64) so tree_aug can consume the repr.

AugFeatureBuilder (rich scalar features — 42 total):
    • last-5 raw power values              (5)  — micro-pattern / persistence
    • lag deltas Δ1, Δ5, Δ15, Δ30         (4)  — momentum at multiple scales
    • rolling means for 9 windows          (9)  — 5 min … 1 day
    • rolling stds for 4 windows           (4)  — volatility / noise level
    • power_stats (avg_hr/day/week/month)  (4)  — long-range context
    • cyclic time features                 (6)  — hour, dow, month
    • autocorr at lags [5,15,30,60]        (4)  — periodicity proxy (no FFT)
    • rolling range (max-min) [30,360,1440](3)  — amplitude / swing
    • EMA at α=[0.1, 0.3, 0.7]            (3)  — trend at 3 time-scales
    ─────────────────────────────────────────
    Total                                  42

All 42 aug features are fed into both:
    • LightTCN trunk (replacing separate time_feats / power_stats args)
    • tree_aug input (42 aug + 64 repr = 106 features)

HybridForecaster:
    tree_aug   : 6× HistGBM on AugFeatures (42) + TCN repr (64) = 106 features
                 → tree exploits learned temporal structure from the TCN
    blend      : per-horizon weights [w_neural, w_aug] summing to 1
                 default: 50/50
                 optional: fit on val set via fit_blend_weights()

Full pipeline
-------------
1. Build AugFeatureBuilder(ds) — precomputes all rolling stats.
2. Train LightTCN via train_aug.py (aug_feats fed to trunk every step).
3. Call hf.fit_trees(feat_builder, ds, train_idx, aug_feats_train, device).
4. Optionally hf.fit_blend_weights(feat_builder, ds, val_idx, aug_feats_val, device).
5. hf.predict_np(x, aug_feats) for inference.
6. hf.save(path) / HybridForecaster.load(path) for persistence.
"""

import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Reuse causal conv building blocks from TCNN_lite (no code duplication)
from models.TCNN_lite import TCNBackbone

HORIZONS = [5, 30, 60, 360, 720, 1440]
HORIZON_NAMES = ["5-min", "30-min", "1-hour", "6-hour", "12-hour", "1-day"]

# ── LightTCN defaults ─────────────────────────────────────────────────────────
SEQ_LEN = 50  # 50-minute history window fed to the TCN
HIDDEN = 16  # TCN hidden channels  (vs 32 in TCNN_lite v2)
N_BLOCKS = 3  # dilations 1, 2, 4  →  RF ≈ 29 steps (29 min)
REPR_DIM = 64  # trunk output fed into tree_aug

# ── Aggregate feature window/parameter constants ──────────────────────────────
_MEAN_WINDOWS = [5, 10, 15, 30, 60, 180, 360, 720, 1440]  # 9 rolling means (steps)
_STD_WINDOWS = [15, 60, 360, 1440]  # 4 rolling stds
_LAG_DELTAS = [1, 5, 15, 30]  # lag differences
_LAST_N = 5  # raw recent values
_AUTOCORR_LAGS = [(5, 30), (15, 60), (30, 60), (60, 120)]  # (lag, window) → 4 features
_RANGE_WINDOWS = [30, 360, 1440]  # rolling max-min → 3 features
_EMA_ALPHAS = [0.1, 0.3, 0.7]  # exponential MA decay rates → 3 features

N_AUG_FEATURES = (
    _LAST_N  # 5
    + len(_LAG_DELTAS)  # 4
    + len(_MEAN_WINDOWS)  # 9
    + len(_STD_WINDOWS)  # 4
    + 4  # power_stats
    + 6  # cyclic time feats
    + len(_AUTOCORR_LAGS)  # 4
    + len(_RANGE_WINDOWS)  # 3
    + len(_EMA_ALPHAS)  # 3
)  # = 42


# ── Multi-scale pool tuned for T=50 ──────────────────────────────────────────


class MultiScalePoolSmall(nn.Module):
    """
    Pools TCN output at 4 scales, tuned for seq_len=50:
        global mean | last-5 flat | mean-10 | mean-20

    Output: (B, hidden * 8)
    """

    LAST_STEPS = 5
    MEAN_WINDOWS = [10, 20]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, hidden, T)
        T = x.shape[-1]
        parts = [x.mean(dim=-1)]  # global mean  (B, hidden)

        # last-LAST_STEPS steps, kept flat (not averaged) for step-level detail
        k = min(self.LAST_STEPS, T)
        last_k = x[:, :, -k:]
        if k < self.LAST_STEPS:
            pad = torch.zeros(
                last_k.shape[0],
                last_k.shape[1],
                self.LAST_STEPS - k,
                device=x.device,
                dtype=x.dtype,
            )
            last_k = torch.cat([pad, last_k], dim=-1)  # (B, hidden, LAST_STEPS)
        parts.append(last_k.flatten(1))  # (B, hidden*LAST_STEPS)

        # averaged windows
        for w in self.MEAN_WINDOWS:
            w_eff = min(w, T)
            parts.append(x[:, :, -w_eff:].mean(dim=-1))  # (B, hidden)

        return torch.cat(parts, dim=-1)
        # total dim: hidden * (1 + LAST_STEPS + len(MEAN_WINDOWS)) = hidden * 8


# ── LightTCN ─────────────────────────────────────────────────────────────────


class LightTCN(nn.Module):
    """
    Lightweight TCN for the hybrid model.

    Key differences from TCNN_lite v2:
        • seq_len=50  (was 1440)  — only last 50 minutes of raw sequence
        • 3 blocks, 16 channels  (was 8 blocks, 32)  — ~6k params vs 48k
        • No Fourier extractor   — replaced by AugFeatureBuilder's richer Fourier
        • Trunk feeds repr_64 to tree_aug as well as producing neural pred

    Forward signature
    -----------------
    x          (B, T, 1)            normalised power window (T = seq_len)
    aug_feats  (B, n_aug_feats)     full 42-feature aug vector (includes
                                    time encoding, power stats, rolling
                                    stats, autocorr, range, EMA)

    Returns
    -------
    pred  (B, 6)        per-horizon predictions
    repr  (B, repr_dim) trunk representation (used by tree_aug)
    """

    HORIZONS = HORIZONS
    HORIZON_NAMES = HORIZON_NAMES

    def __init__(
        self,
        n_features: int = 1,
        seq_len: int = SEQ_LEN,
        hidden: int = HIDDEN,
        num_blocks: int = N_BLOCKS,
        kernel_size: int = 3,
        repr_dim: int = REPR_DIM,
        n_aug_feats: int = N_AUG_FEATURES,
        fnn_hidden: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.seq_len = seq_len
        self._init_kwargs = dict(
            n_features=n_features,
            seq_len=seq_len,
            hidden=hidden,
            num_blocks=num_blocks,
            kernel_size=kernel_size,
            repr_dim=repr_dim,
            n_aug_feats=n_aug_feats,
            fnn_hidden=fnn_hidden,
            dropout=dropout,
        )

        # ── TCN backbone: 3-channel input [power, Δ, Δ²] ─────────────────────
        self.tcn = TCNBackbone(n_features + 2, hidden, num_blocks, kernel_size, dropout)
        self.ms_pool = MultiScalePoolSmall()
        pool_dim = hidden * (
            1 + MultiScalePoolSmall.LAST_STEPS + len(MultiScalePoolSmall.MEAN_WINDOWS)
        )  # hidden * 8

        # ── Shortcut: [current_val, last_delta] (2 scalars) ──────────────────
        n_shortcut = 2
        fnn_in = pool_dim + n_shortcut + n_aug_feats

        # ── Shared trunk → repr_dim ───────────────────────────────────────────
        self.trunk = nn.Sequential(
            nn.Linear(fnn_in, fnn_hidden),
            nn.LayerNorm(fnn_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fnn_hidden, repr_dim),
            nn.LayerNorm(repr_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # ── Per-horizon 2-layer heads ─────────────────────────────────────────
        head_dim = max(16, repr_dim // 4)
        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(repr_dim, head_dim),
                    nn.LayerNorm(head_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(head_dim, 1),
                )
                for _ in HORIZONS
            ]
        )

    def forward(
        self,
        x: torch.Tensor,  # (B, T, 1)
        aug_feats: torch.Tensor,  # (B, n_aug_feats)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (pred: B×6,  repr: B×repr_dim)."""
        x_t = x.permute(0, 2, 1)  # (B, 1, T)
        delta1 = F.pad(torch.diff(x_t, dim=-1), (1, 0))  # (B, 1, T)
        delta2 = F.pad(torch.diff(delta1, dim=-1), (1, 0))  # (B, 1, T)
        x_aug = torch.cat([x_t, delta1, delta2], dim=1)  # (B, 3, T)

        tcn_out = self.tcn(x_aug)  # (B, hidden, T)
        pool = self.ms_pool(tcn_out)  # (B, pool_dim)
        shortcut = torch.cat([x_t[:, 0, -1:], delta1[:, 0, -1:]], dim=-1)  # (B, 2)

        # pool(128) + shortcut(2) + aug_feats(42) = 172
        fused = torch.cat([pool, shortcut, aug_feats], dim=-1)
        repr_ = self.trunk(fused)  # (B, repr_dim)
        pred = torch.cat([h(repr_) for h in self.heads], dim=-1)  # (B, 6)
        return pred, repr_

    # ── Utilities ─────────────────────────────────────────────────────────────

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def receptive_field(self) -> int:
        k = self._init_kwargs["kernel_size"]
        nb = len(self.tcn.net)
        return sum(2 * (k - 1) * (2**i) for i in range(nb)) + 1

    def get_config(self) -> dict:
        return dict(self._init_kwargs)

    @classmethod
    def from_config(cls, cfg: dict) -> "LightTCN":
        valid = {
            "n_features",
            "seq_len",
            "hidden",
            "num_blocks",
            "kernel_size",
            "repr_dim",
            "n_aug_feats",
            "fnn_hidden",
            "dropout",
        }
        return cls(**{k: v for k, v in cfg.items() if k in valid})

    def __repr__(self) -> str:
        c = self._init_kwargs
        return (
            f"LightTCN(params={self.count_parameters():,}, "
            f"seq={c['seq_len']}, hidden={c['hidden']}, "
            f"blocks={c['num_blocks']}, repr_dim={c['repr_dim']}, "
            f"RF≈{self.receptive_field()})"
        )


# ── Rich aggregate feature builder ───────────────────────────────────────────


class AugFeatureBuilder:
    """
    Precomputes rolling statistics over the full normalised power series once,
    then builds 56-feature vectors for any set of scattered sample indices.

    Expensive rolling work happens in __init__ (a few seconds for 2M rows).
    build() is then cheap O(N_samples) look-ups + a batch FFT.

    Parameters
    ----------
    ds      : HouseholdDataset built on the full series
    verbose : print progress messages
    """

    def __init__(self, ds, verbose: bool = True):
        self._ds = ds

        if verbose:
            print("[AugFeatureBuilder] Precomputing rolling statistics …")

        import pandas as pd

        power = ds.power_seq  # full normalised power array, (N_total,) float32

        # Rolling means  (N_total, 9)
        s = pd.Series(power)
        self._means = np.column_stack(
            [
                s.rolling(w, min_periods=1).mean().to_numpy(dtype=np.float32)
                for w in _MEAN_WINDOWS
            ]
        )

        # Rolling stds  (N_total, 4)
        self._stds = np.column_stack(
            [
                s.rolling(w, min_periods=2).std().fillna(0).to_numpy(dtype=np.float32)
                for w in _STD_WINDOWS
            ]
        )

        # Autocorrelations at key lags  (N_total, 4)
        # Each: pearson corr of s[t] vs s[t-lag] over a rolling window
        self._autocorrs = np.column_stack(
            [
                s.rolling(win).corr(s.shift(lag)).fillna(0).to_numpy(dtype=np.float32)
                for (lag, win) in _AUTOCORR_LAGS
            ]
        )

        # Rolling range = max - min  (N_total, 3)
        self._ranges = np.column_stack(
            [
                (
                    s.rolling(w, min_periods=1).max()
                    - s.rolling(w, min_periods=1).min()
                ).to_numpy(dtype=np.float32)
                for w in _RANGE_WINDOWS
            ]
        )

        # Exponential moving averages  (N_total, 3)
        self._emas = np.column_stack(
            [
                s.ewm(alpha=a, adjust=False).mean().to_numpy(dtype=np.float32)
                for a in _EMA_ALPHAS
            ]
        )

        if verbose:
            print(
                f"[AugFeatureBuilder] Ready  "
                f"(series_len={len(power):,}, "
                f"aug_features={N_AUG_FEATURES})"
            )

    @property
    def n_features(self) -> int:
        return N_AUG_FEATURES

    def build(self, ds_indices: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        ds_indices : dataset-level indices (0 … len(ds)-1)

        Returns
        -------
        X : (N, N_AUG_FEATURES=42) float32
        """
        ds = self._ds
        idx = np.asarray(ds_indices, dtype=np.intp) + ds.start  # absolute row indices

        parts = []

        # ── 1. Last 5 raw power values ────────────────────────────────────────
        # Order: oldest first → [t-4, t-3, t-2, t-1, t]
        last5 = np.stack([ds.power_seq[idx - j] for j in range(4, -1, -1)], axis=1)
        parts.append(last5)  # (N, 5)

        # ── 2. Lag deltas ─────────────────────────────────────────────────────
        # power[t] - power[t-j]  for j in [1, 5, 15, 30]
        lags = np.stack(
            [ds.power_seq[idx] - ds.power_seq[idx - j] for j in _LAG_DELTAS], axis=1
        )
        parts.append(lags)  # (N, 4)

        # ── 3. Rolling means ──────────────────────────────────────────────────
        parts.append(self._means[idx])  # (N, 9)

        # ── 4. Rolling stds ───────────────────────────────────────────────────
        parts.append(self._stds[idx])  # (N, 4)

        # ── 5. Long-range power stats (precomputed in dataset) ────────────────
        parts.append(ds.power_stats[idx])  # (N, 4)

        # ── 6. Cyclic time features ───────────────────────────────────────────
        parts.append(ds.time_feats[idx])  # (N, 6)

        # ── 7. Autocorr at key lags ───────────────────────────────────────────
        # Autocorr at key lags (lag, window) pairs
        parts.append(self._autocorrs[idx])  # (N, 4)

        # Rolling range = max - min over [30, 360, 1440] steps
        parts.append(self._ranges[idx])  # (N, 3)

        # Exponential moving averages at alpha=[0.1, 0.3, 0.7]
        parts.append(self._emas[idx])  # (N, 3)

        return np.concatenate(parts, axis=1).astype(np.float32)

    def build_y(self, ds_indices: np.ndarray) -> np.ndarray:
        """Return (N, 6) target matrix for the given dataset-level indices."""
        idx = np.asarray(ds_indices, dtype=np.intp) + self._ds.start
        return self._ds.targets[idx]


# ── Hybrid forecaster ─────────────────────────────────────────────────────────


class HybridForecaster:
    """
    Combines LightTCN with one HistGBM tree ensemble:

        tree_aug   : 6x HistGBM on AugFeatures (42) + TCN repr (64) = 106 features
                     -> tree exploits learned temporal structure from the TCN

    Final prediction for horizon h:
        pred[h] = tree_aug[h](aug_feats ++ tcn_repr)

    Typical usage
    -------------
    hf = HybridForecaster(light_tcn)
    hf.fit_trees(feat_builder, ds, train_idx, aug_feats_train, device=device)
    preds = hf.predict_np(x, aug_feats)
    hf.save(run_dir / "hybrid.pkl")
    """

    def __init__(self, neural: LightTCN):
        self.neural = neural
        self.tree_aug = None  # list[HistGBR], len=6, one per horizon

    # ── Internal helper: extract TCN trunk repr for a set of samples ──────────

    @torch.inference_mode()
    def _extract_repr(
        self,
        ds,
        indices: np.ndarray,
        aug_feats_np: np.ndarray,  # (len(indices), N_AUG_FEATURES)
        device: torch.device,
        batch_size: int = 2048,
    ) -> np.ndarray:
        """Run LightTCN (eval mode) over `indices`, return (N, repr_dim) repr.

        Builds x directly from ds.power_seq to avoid slow per-sample
        __getitem__ calls.  aug_feats_np must be pre-indexed for `indices`.
        """
        self.neural.eval().to(device)

        # Build x tensor directly from the power sequence array
        abs_idx = np.asarray(indices) + ds.start
        seq_len = ds.seq_len if hasattr(ds, "seq_len") else 50
        x_np = np.stack(
            [ds.power_seq[i - seq_len : i] for i in abs_idx], axis=0
        ).astype(np.float32)[
            :, :, np.newaxis
        ]  # (N, seq_len, 1)
        x_t = torch.from_numpy(x_np)
        aug_t = torch.from_numpy(aug_feats_np.astype(np.float32))

        out = []
        for bi in range(0, len(indices), batch_size):
            sl = slice(bi, min(bi + batch_size, len(indices)))
            _, r = self.neural(
                x_t[sl].to(device, non_blocking=True),
                aug_t[sl].to(device, non_blocking=True),
            )
            out.append(r.cpu().numpy())
        return np.concatenate(out, axis=0)  # (N, repr_dim)

    # ── Tree fitting ──────────────────────────────────────────────────────────

    def fit_trees(
        self,
        feat_builder: "AugFeatureBuilder",
        ds,
        train_idx: np.ndarray,
        aug_feats_train: np.ndarray,  # (len(train_idx), N_AUG_FEATURES)
        device: torch.device | None = None,
        hgb_kwargs: dict | None = None,
    ) -> None:
        """
        Extract TCN repr for all training samples, then fit:
            tree_aug on X_aug (42) + repr (64) = 106 features

        Parameters
        ----------
        feat_builder     : AugFeatureBuilder built on ds  (for build_y)
        ds               : HouseholdDataset
        train_idx        : dataset-level indices (train split)
        aug_feats_train  : precomputed (N, 42) aug features for train_idx
        device           : torch device for repr extraction
        hgb_kwargs       : override default HistGBM hyperparameters
        """
        from sklearn.ensemble import HistGradientBoostingRegressor as HGBR

        device = device or torch.device("cpu")
        hgb_kw = dict(
            max_iter=300,
            max_depth=6,
            learning_rate=0.05,
            l2_regularization=0.1,
            random_state=42,
        )
        if hgb_kwargs:
            hgb_kw.update(hgb_kwargs)

        y_train = feat_builder.build_y(train_idx)  # (N, 6)

        print("[HybridForecaster] Extracting TCN repr (train) ...")
        R_train = self._extract_repr(ds, train_idx, aug_feats_train, device)
        X_tree_aug = np.concatenate([aug_feats_train, R_train], axis=1)  # (N, 106)

        self.tree_aug = []
        for h_idx, hname in enumerate(HORIZON_NAMES):
            print(f"  [tree_aug] Fitting {hname} ...")
            m_a = HGBR(**hgb_kw)
            m_a.fit(X_tree_aug, y_train[:, h_idx])
            self.tree_aug.append(m_a)

        print("[HybridForecaster] Tree ensemble ready.")

    # ── Inference ──────────────────────────────────────────────────────────────

    @torch.inference_mode()
    def predict_np(
        self,
        x: torch.Tensor,  # (B, seq_len, 1)
        aug_feats: np.ndarray,  # (B, N_AUG_FEATURES)
        device: torch.device | None = None,
    ) -> np.ndarray:  # (B, 6)
        """Full forward pass via tree_aug. Returns numpy (B, 6) in normalised space."""
        device = device or next(self.neural.parameters()).device
        self.neural.eval()

        aug_t = (
            torch.from_numpy(aug_feats)
            if isinstance(aug_feats, np.ndarray)
            else aug_feats
        )
        _, repr_ = self.neural(x.to(device), aug_t.to(device))
        repr_np = repr_.cpu().numpy()  # (B, repr_dim)

        X_taug = np.concatenate(
            [
                (
                    aug_feats
                    if isinstance(aug_feats, np.ndarray)
                    else aug_feats.cpu().numpy()
                ),
                repr_np,
            ],
            axis=1,
        )
        return np.stack(
            [self.tree_aug[h].predict(X_taug) for h in range(len(HORIZONS))], axis=1
        )

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        path = Path(path)
        state = {
            "tcn_state_dict": self.neural.state_dict(),
            "tcn_config": self.neural.get_config(),
            "tree_aug": self.tree_aug,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)
        print(f"[HybridForecaster] Saved -> {path}")

    @classmethod
    def load(cls, path: str | Path) -> "HybridForecaster":
        with open(path, "rb") as f:
            state = pickle.load(f)
        neural = LightTCN.from_config(state["tcn_config"])
        neural.load_state_dict(state["tcn_state_dict"])
        hf = cls(neural)
        hf.tree_aug = state["tree_aug"]
        print(f"[HybridForecaster] Loaded <- {path}")
        return hf
