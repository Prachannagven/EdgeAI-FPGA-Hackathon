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

AugFeatureBuilder (rich scalar features — 56 total):
    • last-5 raw power values              (5)  — micro-pattern / persistence
    • lag deltas Δ1, Δ5, Δ15, Δ30         (4)  — momentum at multiple scales
    • rolling means for 9 windows          (9)  — 5 min … 1 day
    • rolling stds for 4 windows           (4)  — volatility / noise level
    • power_stats (avg_hr/day/week/month)  (4)  — long-range context
    • cyclic time features                 (6)  — hour, dow, month
    • top-16 Fourier amps (256-step win)  (16)  — sub-hourly periodicity
    • top-8  Fourier amps (1440-step win)  (8)  — daily periodicity
    ─────────────────────────────────────────
    Total                                  56

HybridForecaster:
    tree_plain : 6× HistGBM on AugFeatures (56)
                 → captures tabular structure without neural overhead
    tree_aug   : 6× HistGBM on AugFeatures (56) + TCN repr (64) = 120 features
                 → tree gets access to learned temporal patterns
    blend      : per-horizon weights [w_neural, w_plain, w_aug] summing to 1
                 default: equal thirds
                 optional: fit on val set via fit_blend_weights()

Full pipeline
-------------
1. Train LightTCN with the standard neural training loop (see train_aug.py).
2. Call hf.fit_trees(feat_builder, ds, train_idx, device=device).
3. Optionally call hf.fit_blend_weights(feat_builder, ds, val_idx, device).
4. hf.predict_np(x, time_feats, power_stats, aug_feats) for inference.
5. hf.save(path) / HybridForecaster.load(path) for persistence.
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
_FOURIER_WINS = [(256, 16), (1440, 8)]  # (window, top_k)

N_AUG_FEATURES = (
    _LAST_N
    + len(_LAG_DELTAS)
    + len(_MEAN_WINDOWS)
    + len(_STD_WINDOWS)
    + 4  # power_stats
    + 6  # time_feats
    + sum(k for _, k in _FOURIER_WINS)
)  # = 56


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
    x           (B, T, 1)   normalised power window (T = seq_len)
    time_feats  (B, 6)      cyclic time encoding at current step
    power_stats (B, 4)      rolling power averages from external buffer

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
        n_time_feats: int = 6,
        n_power_stats: int = 4,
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
            n_time_feats=n_time_feats,
            n_power_stats=n_power_stats,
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
        fnn_in = pool_dim + n_time_feats + n_power_stats + n_shortcut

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
        time_feats: torch.Tensor,  # (B, 6)
        power_stats: torch.Tensor,  # (B, 4)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (pred: B×6,  repr: B×repr_dim)."""
        x_t = x.permute(0, 2, 1)  # (B, 1, T)
        delta1 = F.pad(torch.diff(x_t, dim=-1), (1, 0))  # (B, 1, T)
        delta2 = F.pad(torch.diff(delta1, dim=-1), (1, 0))  # (B, 1, T)
        x_aug = torch.cat([x_t, delta1, delta2], dim=1)  # (B, 3, T)

        tcn_out = self.tcn(x_aug)  # (B, hidden, T)
        pool = self.ms_pool(tcn_out)  # (B, pool_dim)
        shortcut = torch.cat([x_t[:, 0, -1:], delta1[:, 0, -1:]], dim=-1)  # (B,2)

        fused = torch.cat([pool, time_feats, power_stats, shortcut], dim=-1)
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
            "n_time_feats",
            "n_power_stats",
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
        X : (N, N_AUG_FEATURES=56) float32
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

        # ── 7. Fourier amplitudes ─────────────────────────────────────────────
        # For each (window, top_k) pair, stack raw power segments then batch-FFT.
        # Amplitudes normalised by DC so the feature is scale-invariant.
        for win, top_k in _FOURIER_WINS:
            # Build (N, win) matrix of power segments ending at t  ─ vectorised
            segs = np.stack(
                [ds.power_seq[idx - win + 1 + t] for t in range(win)], axis=1
            )  # (N, win)  — ~ms for 70k rows
            amps = np.abs(np.fft.rfft(segs, axis=1))  # (N, win//2+1)
            dc = np.maximum(amps[:, :1], 1e-6)
            amps = (amps / dc).astype(np.float32)

            # Top-k by amplitude, independent per sample
            top_idx = np.argpartition(amps, -top_k, axis=1)[:, -top_k:]
            top_amps = np.take_along_axis(amps, top_idx, axis=1)
            parts.append(top_amps)  # (N, top_k)

        return np.concatenate(parts, axis=1).astype(np.float32)

    def build_y(self, ds_indices: np.ndarray) -> np.ndarray:
        """Return (N, 6) target matrix for the given dataset-level indices."""
        idx = np.asarray(ds_indices, dtype=np.intp) + self._ds.start
        return self._ds.targets[idx]


# ── Hybrid forecaster ─────────────────────────────────────────────────────────


class HybridForecaster:
    """
    Combines LightTCN with two HistGBM tree ensembles:

        tree_plain : 6× HistGBM on AugFeatures (56)
                     → pure tabular model; fast, interpretable, no neural overhead
        tree_aug   : 6× HistGBM on AugFeatures (56) + TCN repr (64) = 120 features
                     → tree exploits learned temporal structure from the TCN

    Final prediction per horizon h:
        pred[h] = w[h,0]*neural[h] + w[h,1]*tree_plain[h] + w[h,2]*tree_aug[h]

    Blend weights are equal (1/3 each) by default.
    Call fit_blend_weights() after fit_trees() to optimise them on the val set
    via constrained least-squares (non-negative, sum-to-one per horizon).

    Typical usage
    -------------
    hf = HybridForecaster(light_tcn)
    hf.fit_trees(feat_builder, ds, train_idx, device=device)
    hf.fit_blend_weights(feat_builder, ds, val_idx, device=device)  # optional
    preds = hf.predict_np(x, tf, ps, aug_feats)
    hf.save(run_dir / "hybrid.pkl")
    """

    def __init__(self, neural: LightTCN):
        self.neural = neural
        self.tree_plain = None  # list[HistGBR], len=6, one per horizon
        self.tree_aug = None  # list[HistGBR], len=6, one per horizon
        # blend_w[h] = [w_neural, w_plain, w_aug]  (sums to 1 per horizon)
        self.blend_w = np.full((len(HORIZONS), 3), 1 / 3, dtype=np.float32)

    # ── Internal helper: extract TCN trunk repr for a set of samples ──────────

    @torch.inference_mode()
    def _extract_repr(
        self,
        ds,
        indices: np.ndarray,
        device: torch.device,
        batch_size: int = 1024,
    ) -> np.ndarray:
        """Run LightTCN (eval mode) over `indices`, return (N, repr_dim) repr."""
        from torch.utils.data import DataLoader, Subset

        self.neural.eval().to(device)
        loader = DataLoader(
            Subset(ds, indices),
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )
        out = []
        for x, tf, ps, _ in loader:
            _, r = self.neural(
                x.to(device, non_blocking=True),
                tf.to(device, non_blocking=True),
                ps.to(device, non_blocking=True),
            )
            out.append(r.cpu().numpy())
        return np.concatenate(out, axis=0)  # (N, repr_dim)

    # ── Tree fitting ──────────────────────────────────────────────────────────

    def fit_trees(
        self,
        feat_builder: AugFeatureBuilder,
        ds,
        train_idx: np.ndarray,
        device: torch.device | None = None,
        hgb_kwargs: dict | None = None,
    ) -> None:
        """
        Extract aug features + TCN repr for all training samples, then fit:
            • tree_plain on X_aug           (56 features)
            • tree_aug   on X_aug + repr    (120 features)

        Parameters
        ----------
        feat_builder : AugFeatureBuilder built on ds
        ds           : HouseholdDataset with seq_len == LightTCN.seq_len
        train_idx    : dataset-level indices (train split)
        device       : torch device for repr extraction (defaults to cpu)
        hgb_kwargs   : override default HistGBM hyperparameters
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

        print("\n[HybridForecaster] Building aug features (train) …")
        X_aug = feat_builder.build(train_idx)  # (N, 56)
        y_train = feat_builder.build_y(train_idx)  # (N, 6)

        print("[HybridForecaster] Extracting TCN repr (train) …")
        R_train = self._extract_repr(ds, train_idx, device)  # (N, repr_dim)
        X_tree_aug = np.concatenate([X_aug, R_train], axis=1)  # (N, 120)

        self.tree_plain = []
        self.tree_aug = []
        for h_idx, hname in enumerate(HORIZON_NAMES):
            print(f"  [tree_plain] Fitting {hname} …")
            m_p = HGBR(**hgb_kw)
            m_p.fit(X_aug, y_train[:, h_idx])
            self.tree_plain.append(m_p)

            print(f"  [tree_aug  ] Fitting {hname} …")
            m_a = HGBR(**hgb_kw)
            m_a.fit(X_tree_aug, y_train[:, h_idx])
            self.tree_aug.append(m_a)

        print("[HybridForecaster] Both tree ensembles ready.")

    # ── Blend weight optimisation ─────────────────────────────────────────────

    def fit_blend_weights(
        self,
        feat_builder: AugFeatureBuilder,
        ds,
        val_idx: np.ndarray,
        device: torch.device | None = None,
    ) -> None:
        """
        For each horizon independently, find weights [w_n, w_p, w_a] that
        minimise MAE on the val set subject to: weights >= 0, sum == 1.
        Results stored in self.blend_w.
        """
        from scipy.optimize import minimize
        from torch.utils.data import DataLoader, Subset

        device = device or torch.device("cpu")
        print("\n[HybridForecaster] Fitting blend weights on val set …")

        X_aug = feat_builder.build(val_idx)  # (N, 56)
        y_val = feat_builder.build_y(val_idx)  # (N, 6)
        R_val = self._extract_repr(ds, val_idx, device)  # (N, repr_dim)
        X_taug = np.concatenate([X_aug, R_val], axis=1)  # (N, 120)

        # Neural val predictions
        self.neural.eval()
        loader = DataLoader(
            Subset(ds, val_idx),
            batch_size=1024,
            shuffle=False,
            num_workers=0,
        )
        with torch.inference_mode():
            preds_n = np.concatenate(
                [
                    self.neural(x.to(device), tf.to(device), ps.to(device))[0]
                    .cpu()
                    .numpy()
                    for x, tf, ps, _ in loader
                ],
                axis=0,
            )  # (N, 6)

        for h in range(len(HORIZONS)):
            P = np.stack(
                [
                    preds_n[:, h],
                    self.tree_plain[h].predict(X_aug),
                    self.tree_aug[h].predict(X_taug),
                ],
                axis=1,
            )  # (N, 3)

            res = minimize(
                fun=lambda w: float(np.mean(np.abs(P @ w - y_val[:, h]))),
                x0=np.array([1 / 3, 1 / 3, 1 / 3]),
                method="SLSQP",
                constraints={"type": "eq", "fun": lambda w: float(w.sum() - 1)},
                bounds=[(0.0, 1.0)] * 3,
                options={"ftol": 1e-6},
            )
            self.blend_w[h] = res.x.astype(np.float32)
            print(
                f"  {HORIZON_NAMES[h]:>8s}  "
                f"w=[neural={self.blend_w[h,0]:.3f}, "
                f"plain={self.blend_w[h,1]:.3f}, "
                f"aug={self.blend_w[h,2]:.3f}]"
            )

    # ── Inference ─────────────────────────────────────────────────────────────

    @torch.inference_mode()
    def predict_np(
        self,
        x: torch.Tensor,  # (B, seq_len, 1)
        time_feats: torch.Tensor,  # (B, 6)
        power_stats: torch.Tensor,  # (B, 4)
        aug_feats: np.ndarray,  # (B, 56)
        device: torch.device | None = None,
    ) -> np.ndarray:  # (B, 6)
        """Full blended forward pass. Returns numpy (B, 6) in normalised space."""
        device = device or next(self.neural.parameters()).device
        self.neural.eval()

        pred_n, repr_ = self.neural(
            x.to(device), time_feats.to(device), power_stats.to(device)
        )
        pred_n = pred_n.cpu().numpy()  # (B, 6)
        repr_ = repr_.cpu().numpy()  # (B, repr_dim)

        X_taug = np.concatenate([aug_feats, repr_], axis=1)  # (B, 120)

        out = np.zeros((len(pred_n), len(HORIZONS)), dtype=np.float32)
        for h in range(len(HORIZONS)):
            w = self.blend_w[h]
            out[:, h] = (
                w[0] * pred_n[:, h]
                + w[1] * self.tree_plain[h].predict(aug_feats)
                + w[2] * self.tree_aug[h].predict(X_taug)
            )
        return out

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        path = Path(path)
        state = {
            "tcn_state_dict": self.neural.state_dict(),
            "tcn_config": self.neural.get_config(),
            "tree_plain": self.tree_plain,
            "tree_aug": self.tree_aug,
            "blend_w": self.blend_w,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)
        print(f"[HybridForecaster] Saved → {path}")

    @classmethod
    def load(cls, path: str | Path) -> "HybridForecaster":
        with open(path, "rb") as f:
            state = pickle.load(f)
        neural = LightTCN.from_config(state["tcn_config"])
        neural.load_state_dict(state["tcn_state_dict"])
        hf = cls(neural)
        hf.tree_plain = state["tree_plain"]
        hf.tree_aug = state["tree_aug"]
        hf.blend_w = state["blend_w"]
        print(f"[HybridForecaster] Loaded ← {path}")
        return hf
