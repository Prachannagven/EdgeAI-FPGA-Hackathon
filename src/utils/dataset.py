"""
utils/dataset.py
----------------
PyTorch Dataset and feature helpers for the household power forecasting task.

Data schema (1-minute resolution):
    Timestamp, Global_active_power, Global_reactive_power, Voltage,
    Global_intensity, Sub_metering_1, Sub_metering_2,
    Sub_metering_3, Sub_metering_remainder

Key design decision – power_stats
----------------------------------
The four rolling averages [avg_hr, avg_day, avg_week, avg_month] are computed
from the *full available history* at each time-step using pandas rolling() on
the entire series.  This means:

  • seq_len can be as small as you like (edge-device memory budget)
  • power_stats still carry multi-week/month context
  • If fewer than N steps exist before time t, the average is computed over
    however many steps *are* available (min_periods=1 in rolling).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# ── Constants ──────────────────────────────────────────────────────────────────

FEATURE_COLS = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
    "Sub_metering_remainder",
]
TARGET_COL = "Global_active_power"

# The TCN sequence input uses only the power channel.
# All 8 features are still used for scaler fitting and baseline models,
# but the model only receives Global_active_power as its time-series input.
TCN_FEATURE_COLS = ["Global_active_power"]  # (T, 1) fed to the model

# Forecast horizons in minutes (= steps at 1-min resolution)
HORIZONS = [5, 30, 60, 360, 720, 1440]
HORIZON_NAMES = ["5-min", "30-min", "1-hour", "6-hour", "12-hour", "1-day"]

# Rolling window sizes for power_stats (minutes)
STAT_WINDOWS = {
    "avg_past_hour": 60,
    "avg_past_day": 1_440,
    "avg_past_week": 10_080,
    "avg_past_month": 43_200,  # 30 days
}


# ── Cyclic time encoding ───────────────────────────────────────────────────────


def cyclic_time_features(timestamps: pd.Series) -> np.ndarray:
    """
    Return (N, 6) array of [sin_hour, cos_hour, sin_dow, cos_dow,
                             sin_month, cos_month] in [-1, 1].
    """
    h = timestamps.dt.hour + timestamps.dt.minute / 60.0
    dw = timestamps.dt.dayofweek.astype(float)
    mo = (timestamps.dt.month - 1).astype(float)

    feats = np.column_stack(
        [
            np.sin(2 * np.pi * h / 24),
            np.cos(2 * np.pi * h / 24),
            np.sin(2 * np.pi * dw / 7),
            np.cos(2 * np.pi * dw / 7),
            np.sin(2 * np.pi * mo / 12),
            np.cos(2 * np.pi * mo / 12),
        ]
    )
    return feats.astype(np.float32)


# ── Rolling power stats ────────────────────────────────────────────────────────


def compute_power_stats(power: pd.Series) -> np.ndarray:
    """
    Compute four causal rolling means of Global_active_power over the full
    series.  min_periods=1 ensures every time-step has a valid (partial)
    average even when history is shorter than the window.

    Returns (N, 4) float32 array:
        [avg_past_hour, avg_past_day, avg_past_week, avg_past_month]
    """
    cols = []
    for window in STAT_WINDOWS.values():
        # .shift(1) makes the window strictly *past* (no current step leakage)
        rolled = power.shift(1).rolling(window=window, min_periods=1).mean()
        # At t=0 shift produces NaN; fill with the first valid power value
        rolled = rolled.fillna(power.iloc[0])
        cols.append(rolled.values)
    return np.column_stack(cols).astype(np.float32)


# ── Dataset ───────────────────────────────────────────────────────────────────


class HouseholdDataset(Dataset):
    """
    Sliding-window dataset for multi-horizon power forecasting.

    Parameters
    ----------
    df         : DataFrame with FEATURE_COLS + Timestamp index/column, sorted
    scaler     : fitted sklearn StandardScaler (or None to fit a new one in-place)
    seq_len    : context window passed to the model as `x`
    fit_scaler : if True, fit scaler on this split (use only for train split)

    Sample structure
    ----------------
    x           : (seq_len, 1)  normalised Global_active_power window
                  (scaler is fit on all 8 channels for consistency with
                  power_stats, but only the power column is returned as x)
    time_feats  : (6,)          cyclic time features at current step
    power_stats : (4,)          normalised rolling averages  ← from full series
    y           : (6,)          mean normalised power over each future horizon
                  i.e. y[h] = mean(power[i+1 : i+horizon_steps+1])
                  This represents total energy consumed (proportional to mean
                  rate) rather than the instantaneous value at step +h.

    The largest horizon (1440) is always required, so the usable index range is
    [seq_len, N - max_horizon].
    """

    def __init__(
        self,
        df: pd.DataFrame,
        scaler=None,
        seq_len: int = 1440,
        fit_scaler: bool = False,
    ):
        from sklearn.preprocessing import StandardScaler

        df = df.reset_index(drop=False) if "Timestamp" not in df.columns else df.copy()
        df["Timestamp"] = pd.to_datetime(df["Timestamp"])
        df = df.sort_values("Timestamp").reset_index(drop=True)

        self.seq_len = seq_len

        # ── Fit / apply scaler ────────────────────────────────────────────────
        if scaler is None:
            scaler = StandardScaler()
            fit_scaler = True

        raw_feats = df[FEATURE_COLS].values.astype(np.float32)
        if fit_scaler:
            scaler.fit(raw_feats)
        self.scaler = scaler

        self.features = scaler.transform(raw_feats)  # (N, 8)

        # Pre-extract the power column as a contiguous 1-D array so that
        # __getitem__ slicing hits a contiguous memory block (faster for
        # DataLoader workers and avoids non-contiguous → copy overhead).
        self.power_seq = np.ascontiguousarray(
            self.features[:, 0], dtype=np.float32
        )  # (N,)

        # ── Cyclic time features (not normalised; already in [-1,1]) ──────────
        self.time_feats = cyclic_time_features(df["Timestamp"])  # (N, 6)

        # ── Rolling power stats, then normalise via scaler's power-channel ───
        # Compute in original (un-scaled) space, then apply the scaler's
        # mean/std for the target column so they're on the same scale as x.
        raw_power_stats = compute_power_stats(df[TARGET_COL])  # (N, 4)
        p_mean = scaler.mean_[0]
        p_std = np.sqrt(scaler.var_[0])
        self.power_stats = (raw_power_stats - p_mean) / p_std  # (N, 4)

        # ── Targets ─────────────────────────────────────────────────────────
        # Mean normalised Global_active_power over each future horizon window.
        # For step i, horizon h:  target = mean(power[i+1 : i+h+1])
        # This represents total energy consumed (proportional to mean rate)
        # rather than just the instantaneous value at step +h.
        power_scaled = self.features[:, 0]  # (N,)
        N = len(power_scaled)
        cs = np.concatenate([[0.0], np.cumsum(power_scaled)])  # (N+1,)
        horizon_targets = []
        for h in HORIZONS:
            t = np.empty(N, dtype=np.float32)
            valid = N - h  # indices 0 .. N-h-1 are within bounds
            # mean(power[i+1:i+h+1]) = (cs[i+h+1] - cs[i+1]) / h
            t[:valid] = (cs[h + 1 : N + 1] - cs[1 : N - h + 1]) / h
            t[valid:] = t[valid - 1]  # pad end with last valid value (never sampled)
            horizon_targets.append(t)
        self.targets = np.stack(horizon_targets, axis=1)  # (N, 6)

        # Valid index range: need seq_len past steps AND max_horizon future steps
        self.max_horizon = max(HORIZONS)
        self.start = seq_len
        self.end = len(df) - self.max_horizon

    def __len__(self) -> int:
        return max(0, self.end - self.start)

    def __getitem__(self, idx: int):
        i = idx + self.start
        # Contiguous 1-D slice → unsqueeze is cheaper than a strided 2-D slice
        x = torch.from_numpy(self.power_seq[i - self.seq_len : i]).unsqueeze(
            -1
        )  # (T, 1)
        time_feats = torch.from_numpy(self.time_feats[i].copy())  # (6,)
        power_stats = torch.from_numpy(self.power_stats[i].copy())  # (4,)
        y = torch.from_numpy(self.targets[i].copy())  # (6,)
        return x, time_feats, power_stats, y


# ── Sklearn baseline feature builder ─────────────────────────────────────────


def make_baseline_features(
    df: pd.DataFrame,
    scaler,
    seq_len: int = 1440,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build flat feature vectors and target matrix for sklearn baselines.

    Features (per sample):
        • Last value of each of the 8 channels (current reading)
        • power_stats: [avg_hr, avg_day, avg_week, avg_month]
        • cyclic time features (6)
        • last-step delta of Global_active_power (momentum signal)

    Returns
    -------
    X : (N_samples, n_features)
    y : (N_samples, 6)   – normalised targets
    """
    df = df.reset_index(drop=False) if "Timestamp" not in df.columns else df.copy()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df = df.sort_values("Timestamp").reset_index(drop=True)

    raw_feats = df[FEATURE_COLS].values.astype(np.float32)
    features = scaler.transform(raw_feats)
    time_feats = cyclic_time_features(df["Timestamp"])

    raw_stats = compute_power_stats(df[TARGET_COL])
    p_mean, p_std = scaler.mean_[0], np.sqrt(scaler.var_[0])
    power_stats = (raw_stats - p_mean) / p_std

    power_scaled = features[:, 0]
    # Mean power over each future horizon window (same definition as HouseholdDataset)
    N = len(power_scaled)
    cs = np.concatenate([[0.0], np.cumsum(power_scaled)])  # (N+1,)
    horizon_targets = []
    for h in HORIZONS:
        t = np.empty(N, dtype=np.float32)
        valid = N - h
        t[:valid] = (cs[h + 1 : N + 1] - cs[1 : N - h + 1]) / h
        t[valid:] = t[valid - 1]
        horizon_targets.append(t)
    targets = np.stack(horizon_targets, axis=1)  # (N, 6)

    max_h = max(HORIZONS)
    indices = np.arange(seq_len, len(df) - max_h)

    last_vals = features[indices]  # (N, 8)
    stats = power_stats[indices]  # (N, 4)
    times = time_feats[indices]  # (N, 6)
    delta = (features[indices, 0] - features[indices - 1, 0]).reshape(-1, 1)  # (N, 1)

    X = np.concatenate([last_vals, stats, times, delta], axis=1).astype(np.float32)
    y = targets[indices]
    return X, y


# ── Baseline features from pre-built dataset (for scattered-index splits) ─────


def make_baseline_features_indexed(
    ds: "HouseholdDataset",
    ds_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build flat baseline feature matrix directly from a HouseholdDataset's
    precomputed arrays, using an arbitrary set of dataset-level indices.

    This avoids re-running rolling stats / scaler transforms and works with
    non-contiguous (e.g. randomly scattered) sample pools.

    Parameters
    ----------
    ds         : HouseholdDataset built on the full series
    ds_indices : 1-D array of dataset-level indices (0 … len(ds)-1)

    Returns
    -------
    X : (N, n_features)  flat feature vectors
    y : (N, 6)           normalised horizon targets
    """
    rows = np.asarray(ds_indices, dtype=np.intp) + ds.start  # row indices into arrays

    last_vals = ds.features[rows]  # (N, 8)
    stats = ds.power_stats[rows]  # (N, 4)
    times = ds.time_feats[rows]  # (N, 6)
    delta = (ds.power_seq[rows] - ds.power_seq[rows - 1]).reshape(-1, 1)  # (N, 1)

    X = np.concatenate([last_vals, stats, times, delta], axis=1).astype(np.float32)
    y = ds.targets[rows]  # (N, 6)
    return X, y
