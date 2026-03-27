import json
import math
import pickle
from datetime import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# ── Constants ─────────────────────────────────────────────────────────────────
TCN_SEQ_LEN = 64  # timesteps fed to the TCN (single power channel)
WINDOW_SIZE = 256  # legacy raw-kW look-back window for training statistics
ROLLING_WIN = 1440  # deployed rolling window used for per-sample z-score
FEATURE_MODE_RTL = "rtl"
FEATURE_MODE_LEGACY = "legacy"

# Per-timestep feature columns pre-computed in preprocess_df()
_POINT_FEATS = [
    "month_sin",
    "month_cos",
    "week_sin",
    "week_cos",
    "dow_sin",
    "dow_cos",
    "hour_sin",
    "hour_cos",
    "minute_sin",
    "minute_cos",
    "day_sin",
    "day_cos",
    "is_weekend",
    "is_night",
    "delta",
    "delta2",
]
# 16 point feats + 5 window stats (mean, var, std, min, max) + 3 autocorr lags
AUG_DIM = len(_POINT_FEATS) + 8  # = 24

_HORIZON_LABELS = ["t+1", "t+10", "t+30", "t+60", "t+360", "t+720", "t+1440"]

_Q11_SCALE = 2048.0


def _clip_i16(arr: np.ndarray) -> np.ndarray:
    return np.clip(np.round(arr), -32768, 32767).astype(np.int16)


def _clamp16(v: np.ndarray | int) -> np.ndarray | int:
    return np.clip(v, -32768, 32767)


def _rolling_zscore_q11(power: np.ndarray, window: int = ROLLING_WIN) -> np.ndarray:
    power64 = power.astype(np.float64, copy=False)
    prefix = np.concatenate(([0.0], np.cumsum(power64)))
    prefix_sq = np.concatenate(([0.0], np.cumsum(power64 * power64)))
    out = np.zeros(len(power64), dtype=np.int64)

    idx = np.arange(window, len(power64))
    hist_sum = prefix[idx] - prefix[idx - window]
    hist_sum_sq = prefix_sq[idx] - prefix_sq[idx - window]
    mean = hist_sum / window
    ex2 = hist_sum_sq / window
    var = np.maximum(ex2 - mean * mean, 0.0)
    std = np.sqrt(var) + 1e-6
    z = ((power64[idx] - mean) / std).astype(np.float32)
    out[idx] = _clip_i16(z * _Q11_SCALE).astype(np.int64)
    return out


def _q11_feature_values(df: pd.DataFrame) -> np.ndarray:
    ts = df["Timestamp"]
    month = ts.dt.month.to_numpy(dtype=np.int32)
    week = ts.dt.isocalendar().week.to_numpy(dtype=np.int32)
    dow = ts.dt.dayofweek.to_numpy(dtype=np.int32)
    hour = ts.dt.hour.to_numpy(dtype=np.int32)
    minute = ts.dt.minute.to_numpy(dtype=np.int32)
    day = ts.dt.day.to_numpy(dtype=np.int32)

    feats = np.stack(
        [
            np.round(np.sin(2 * np.pi * month / 12) * _Q11_SCALE),
            np.round(np.cos(2 * np.pi * month / 12) * _Q11_SCALE),
            np.round(np.sin(2 * np.pi * week / 52) * _Q11_SCALE),
            np.round(np.cos(2 * np.pi * week / 52) * _Q11_SCALE),
            np.round(np.sin(2 * np.pi * dow / 7) * _Q11_SCALE),
            np.round(np.cos(2 * np.pi * dow / 7) * _Q11_SCALE),
            np.round(np.sin(2 * np.pi * hour / 24) * _Q11_SCALE),
            np.round(np.cos(2 * np.pi * hour / 24) * _Q11_SCALE),
            np.round(np.sin(2 * np.pi * minute / 60) * _Q11_SCALE),
            np.round(np.cos(2 * np.pi * minute / 60) * _Q11_SCALE),
            np.round(np.sin(2 * np.pi * day / 31) * _Q11_SCALE),
            np.round(np.cos(2 * np.pi * day / 31) * _Q11_SCALE),
            ((dow >= 5).astype(np.int32) << 11),
            (((hour >= 22) | (hour < 6)).astype(np.int32) << 11),
        ],
        axis=1,
    )
    return _clamp16(feats).astype(np.int64)


def _compute_rtl_aug_features(windows_q11: np.ndarray, df: pd.DataFrame, indices: np.ndarray) -> np.ndarray:
    aug = np.zeros((len(indices), AUG_DIM), dtype=np.int64)
    aug[:, :14] = _q11_feature_values(df)[indices - 1]

    p_last = windows_q11[:, -1].astype(np.int64)
    p_prev = windows_q11[:, -2].astype(np.int64)
    p_prev2 = windows_q11[:, -3].astype(np.int64)
    p_prev3 = windows_q11[:, -4].astype(np.int64)
    delta_last = p_last - p_prev
    delta_pp = p_prev2 - p_prev3
    aug[:, 14] = _clamp16((delta_last + 1) >> 1)
    aug[:, 15] = _clamp16((delta_last - delta_pp + 1) >> 1)

    acc_sum = windows_q11.astype(np.int64).sum(axis=1)
    acc_sum_sq = (windows_q11.astype(np.int64) * windows_q11.astype(np.int64)).sum(axis=1)
    mean_q12 = (acc_sum + 32) >> 6
    ex2_q24 = acc_sum_sq >> 6
    var_q24 = ex2_q24 - mean_q12 * mean_q12
    var_q24 = np.clip(var_q24, 0, 0xFFFF_FFFF).astype(np.int64)

    aug[:, 16] = _clamp16((mean_q12 + 1) >> 1)
    aug[:, 17] = _clamp16(var_q24 >> 13)
    aug[:, 18] = _clamp16(np.array([math.isqrt(int(v)) >> 1 for v in var_q24], dtype=np.int64))
    aug[:, 19] = _clamp16((windows_q11.min(axis=1).astype(np.int64) + 1) >> 1)
    aug[:, 20] = _clamp16((windows_q11.max(axis=1).astype(np.int64) + 1) >> 1)

    lag2 = windows_q11[:, -2].astype(np.int64)
    lag6 = windows_q11[:, -6].astype(np.int64)
    lag11 = windows_q11[:, -11].astype(np.int64)
    pos = p_last > 0
    neg = p_last < 0
    aug[pos, 21] = _clamp16((lag2[pos] + 1) >> 1)
    aug[pos, 22] = _clamp16((lag6[pos] + 1) >> 1)
    aug[pos, 23] = _clamp16((lag11[pos] + 1) >> 1)
    aug[neg, 21] = _clamp16(((-lag2[neg]) + 1) >> 1)
    aug[neg, 22] = _clamp16(((-lag6[neg]) + 1) >> 1)
    aug[neg, 23] = _clamp16(((-lag11[neg]) + 1) >> 1)
    return aug.astype(np.float32) / np.float32(_Q11_SCALE)


def _build_legacy_samples(df: pd.DataFrame, indices: np.ndarray, window_size: int) -> tuple[np.ndarray, np.ndarray]:
    power = df["Global_active_power"].to_numpy(dtype=np.float32)
    precomp = df[_POINT_FEATS].to_numpy(dtype=np.float32)
    col_idx = np.arange(window_size)[None, :]
    win_offsets = indices[:, None] - window_size + col_idx
    windows = power[win_offsets]

    tcn_raw = windows[:, -TCN_SEQ_LEN:]
    win_mu = windows.mean(axis=1, keepdims=True)
    win_sig = windows.std(axis=1, keepdims=True) + 1e-6
    x_tcn = ((tcn_raw - win_mu) / win_sig).astype(np.float32)

    w_mean = windows.mean(axis=1)
    w_var = windows.var(axis=1)
    w_std = windows.std(axis=1)
    w_min = windows.min(axis=1)
    w_max = windows.max(axis=1)
    p_last = windows[:, -1]
    denom = np.abs(p_last) + 1e-6
    acl1 = p_last * windows[:, -2] / denom
    acl5 = p_last * windows[:, -6] / denom
    acl10 = p_last * windows[:, -11] / denom
    win_feats = np.stack([w_mean, w_var, w_std, w_min, w_max, acl1, acl5, acl10], axis=1).astype(np.float32)
    x_aug = np.concatenate([precomp[indices - 1], win_feats], axis=1)
    return x_tcn, x_aug


def _build_rtl_samples(df: pd.DataFrame, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    power = df["Global_active_power"].to_numpy(dtype=np.float32)
    z_q11 = _rolling_zscore_q11(power)
    col_idx = np.arange(TCN_SEQ_LEN)[None, :]
    win_offsets = indices[:, None] - TCN_SEQ_LEN + col_idx
    windows_q11 = z_q11[win_offsets]
    x_tcn = windows_q11.astype(np.float32) / np.float32(_Q11_SCALE)
    x_aug = _compute_rtl_aug_features(windows_q11, df, indices)
    return x_tcn, x_aug


# ── Feature Engineering ───────────────────────────────────────────────────────


def preprocess_df(df: pd.DataFrame) -> pd.DataFrame:
    """Parse timestamps and add all per-timestep feature columns to a copy of *df*."""
    df = df.copy()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    ts = df["Timestamp"]

    month = ts.dt.month.to_numpy()
    week = ts.dt.isocalendar().week.to_numpy(dtype=np.int32)
    dow = ts.dt.dayofweek.to_numpy()
    hour = ts.dt.hour.to_numpy()
    minute = ts.dt.minute.to_numpy()
    day = ts.dt.day.to_numpy()

    df["month_sin"] = np.sin(2 * np.pi * month / 12).astype(np.float32)
    df["month_cos"] = np.cos(2 * np.pi * month / 12).astype(np.float32)
    df["week_sin"] = np.sin(2 * np.pi * week / 52).astype(np.float32)
    df["week_cos"] = np.cos(2 * np.pi * week / 52).astype(np.float32)
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7).astype(np.float32)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7).astype(np.float32)
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24).astype(np.float32)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24).astype(np.float32)
    df["minute_sin"] = np.sin(2 * np.pi * minute / 60).astype(np.float32)
    df["minute_cos"] = np.cos(2 * np.pi * minute / 60).astype(np.float32)
    df["day_sin"] = np.sin(2 * np.pi * day / 31).astype(np.float32)
    df["day_cos"] = np.cos(2 * np.pi * day / 31).astype(np.float32)
    df["is_weekend"] = (dow >= 5).astype(np.float32)
    df["is_night"] = ((hour >= 22) | (hour < 6)).astype(np.float32)

    power = df["Global_active_power"].to_numpy(dtype=np.float32)
    delta = np.zeros(len(power), dtype=np.float32)
    delta[1:] = power[1:] - power[:-1]
    delta2 = np.zeros(len(power), dtype=np.float32)
    delta2[2:] = delta[2:] - delta[:-2]
    df["delta"] = delta
    df["delta2"] = delta2

    return df


# ── Neural Network Modules ────────────────────────────────────────────────────


class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size, padding=pad, dilation=dilation
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size, padding=pad, dilation=dilation
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.downsample = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else None
        )

    def forward(self, x):
        residual = x if self.downsample is None else self.downsample(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        # causal padding may add extra time steps — trim to match
        t = min(out.shape[-1], residual.shape[-1])
        return F.relu(out[..., :t] + residual[..., :t])


class TCNBackbone(nn.Module):
    def __init__(self, input_channels=1, hidden_channels=64, num_blocks=3):
        super().__init__()
        blocks = []
        for i in range(num_blocks):
            in_ch = input_channels if i == 0 else hidden_channels
            blocks.append(
                TemporalBlock(in_ch, hidden_channels, kernel_size=3, dilation=2**i)
            )
        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        return self.pool(self.blocks(x)).squeeze(-1)  # (B, hidden_channels)


class FNNHead(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, output_dim=7):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.net(x)


class TCNN_lite(nn.Module):
    def __init__(
        self,
        tcn_input_channels=1,
        tcn_hidden=64,
        tcn_blocks=3,
        aug_dim=AUG_DIM,
        fnn_hidden=128,
        output_dim=7,
    ):
        super().__init__()
        self.tcn = TCNBackbone(tcn_input_channels, tcn_hidden, tcn_blocks)
        self.aug_bn = nn.BatchNorm1d(aug_dim)
        self.fnn = FNNHead(tcn_hidden + aug_dim, fnn_hidden, output_dim)

    def forward(self, x_tcn, x_aug):
        return self.fnn(torch.cat([self.tcn(x_tcn), self.aug_bn(x_aug)], dim=-1))


# ── GPU Data Store ────────────────────────────────────────────────────────────


class GPUDataStore:
    """
    Precomputes all features/targets as contiguous tensors and moves them
    to the target device (GPU).  Batching is done via torch.randperm —
    zero CPU→GPU copies during training.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        num_samples: int = 100_000,
        window_size: int = WINDOW_SIZE,
        feature_mode: str = FEATURE_MODE_RTL,
        train: bool = True,
        val_split: float = 0.2,
        random_seed: int = 42,
    ):
        power = df["Global_active_power"].to_numpy(dtype=np.float32)

        n = len(power)
        if feature_mode == FEATURE_MODE_RTL:
            start_idx = max(ROLLING_WIN, TCN_SEQ_LEN)
        elif feature_mode == FEATURE_MODE_LEGACY:
            start_idx = window_size
        else:
            raise ValueError(f"Unsupported feature_mode: {feature_mode}")

        valid = np.arange(start_idx, n - 1440)
        rng = np.random.default_rng(random_seed)
        sel = rng.choice(valid, size=min(num_samples, len(valid)), replace=False)

        split = int(len(sel) * (1 - val_split))
        indices = sel[:split] if train else sel[split:]
        M = len(indices)

        print(f"  Precomputing {'train' if train else 'val'} features ({M} samples) …")

        if feature_mode == FEATURE_MODE_RTL:
            x_tcn_np, x_aug_np = _build_rtl_samples(df, indices)
        else:
            x_tcn_np, x_aug_np = _build_legacy_samples(df, indices, window_size)

        # ── Targets: multi-horizon average power (vectorised) ─────────
        fut_offsets = indices[:, None] + np.arange(1440)[None, :]  # (M, 1440)
        futures = power[fut_offsets]  # (M, 1440)

        y_np = np.stack(
            [
                futures[:, 0],
                futures[:, :10].mean(axis=1),
                futures[:, :30].mean(axis=1),
                futures[:, :60].mean(axis=1),
                futures[:, :360].mean(axis=1),
                futures[:, :720].mean(axis=1),
                futures[:, :1440].mean(axis=1),
            ],
            axis=1,
        ).astype(
            np.float32
        )  # (M, 7)

        # ── Store as contiguous tensors (CPU for now) ─────────────────
        self.x_tcn = torch.from_numpy(np.ascontiguousarray(x_tcn_np)).unsqueeze(
            1
        )  # (M, 1, 32)
        self.x_aug = torch.from_numpy(np.ascontiguousarray(x_aug_np))  # (M, 24)
        self.y = torch.from_numpy(np.ascontiguousarray(y_np))  # (M, 7)
        self.is_train = train

        del futures

    def to(self, device: torch.device) -> "GPUDataStore":
        """Move all tensors to *device* (typically CUDA) in one shot."""
        self.x_tcn = self.x_tcn.to(device, non_blocking=True)
        self.x_aug = self.x_aug.to(device, non_blocking=True)
        self.y = self.y.to(device, non_blocking=True)
        return self

    def __len__(self):
        return self.x_tcn.shape[0]

    def batches(self, batch_size: int):
        """Yield (x_tcn, x_aug, y) mini-batches.  Shuffles if train."""
        N = len(self)
        if self.is_train:
            idx = torch.randperm(N, device=self.x_tcn.device)
        else:
            idx = torch.arange(N, device=self.x_tcn.device)
        for start in range(0, N, batch_size):
            bi = idx[start : start + batch_size]
            yield self.x_tcn[bi], self.x_aug[bi], self.y[bi]

    @property
    def num_batches(self):
        """Approximate batch count (matches len of batches())."""
        return (len(self) + 63) // 64  # updated in create_gpu_data


# ── Loss ──────────────────────────────────────────────────────────────────────


def weighted_huber_loss(
    pred: torch.Tensor, target: torch.Tensor, device: torch.device
) -> torch.Tensor:
    return F.huber_loss(pred, target)


# ── Data Creation ─────────────────────────────────────────────────────────────


def create_gpu_data(
    file_path: str,
    device: torch.device,
    batch_size: int = 64,
    num_samples: int = 100_000,
    feature_mode: str = FEATURE_MODE_RTL,
):
    """Build train/val GPUDataStores and move them to *device*."""
    df = preprocess_df(pd.read_csv(file_path))
    train_data = GPUDataStore(
        df, num_samples=num_samples, feature_mode=feature_mode, train=True
    ).to(device)
    val_data = GPUDataStore(
        df, num_samples=num_samples, feature_mode=feature_mode, train=False
    ).to(device)
    # store batch_size so .num_batches can use it
    train_data._batch_size = batch_size
    val_data._batch_size = batch_size
    return train_data, val_data


# ── Baseline Tree Models ──────────────────────────────────────────────────────


def _collect_flat_xy(store: GPUDataStore):
    """Return (X, Y) as numpy arrays from a GPUDataStore."""
    x_tcn = store.x_tcn.cpu()
    x_aug = store.x_aug.cpu()
    X = torch.cat([x_tcn.reshape(x_tcn.size(0), -1), x_aug], dim=1).numpy()
    Y = store.y.cpu().numpy()
    return X, Y


def train_baselines(
    train_data: GPUDataStore, val_data: GPUDataStore, save_dir: Path
) -> dict:
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.metrics import mean_absolute_error
    from sklearn.multioutput import MultiOutputRegressor

    print("Collecting features for baseline models …")
    X_train, y_train = _collect_flat_xy(train_data)
    X_val, y_val = _collect_flat_xy(val_data)
    print(f"  X_train {X_train.shape}  y_train {y_train.shape}")

    baselines: dict = {
        # 50 shallow trees × 7 outputs ≈ comparable parameter count to the TCN
        "HistGBM": MultiOutputRegressor(
            HistGradientBoostingRegressor(
                max_iter=50, learning_rate=0.1, max_depth=4, random_state=42
            ),
            n_jobs=-1,
        ),
    }

    try:
        from xgboost import XGBRegressor

        baselines["XGBoost"] = MultiOutputRegressor(
            XGBRegressor(
                n_estimators=50,
                learning_rate=0.1,
                max_depth=4,
                tree_method="hist",
                verbosity=0,
                random_state=42,
            ),
            n_jobs=-1,
        )
    except ImportError:
        print("  xgboost not installed — skipping XGBoost baseline.")

    try:
        import lightgbm as lgb

        baselines["LightGBM"] = MultiOutputRegressor(
            lgb.LGBMRegressor(
                n_estimators=50,
                learning_rate=0.1,
                max_depth=4,
                verbose=-1,
                random_state=42,
            ),
            n_jobs=-1,
        )
    except ImportError:
        print("  lightgbm not installed — skipping LightGBM baseline.")

    all_results: dict = {}
    for name, model in baselines.items():
        print(f"  Training {name} …")
        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        mae = mean_absolute_error(y_val, pred, multioutput="raw_values").tolist()
        all_results[name] = {
            "val_mae_per_target": mae,
            "val_mae_mean": float(np.mean(mae)),
        }
        print(f"    {name}  val MAE mean: {np.mean(mae):.4f}")
        for lbl, m in zip(_HORIZON_LABELS, mae):
            print(f"      {lbl:>7}  {m:.4f}")
        with open(save_dir / f"baseline_{name}.pkl", "wb") as fh:
            pickle.dump(model, fh)

    with open(save_dir / "baseline_results.json", "w") as fh:
        json.dump(all_results, fh, indent=2)
    print(f"  Baseline results → {save_dir / 'baseline_results.json'}")
    return all_results


# ── Neural Network Training ───────────────────────────────────────────────────


def train(
    file_path: str,
    model_name: str = "tcnn_lite",
    save_dir=None,
    epochs: int = 50,
    batch_size: int = 128,
    num_samples: int = 200_000,
    lr: float = 1e-3,
    feature_mode: str = FEATURE_MODE_RTL,
):
    run_id = dt.now().strftime("%Y%m%d_%H%M%S")
    if save_dir is None:
        save_dir = "./weights/model_weights/"
    run_dir = Path(save_dir) / f"{model_name}_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Run directory: {run_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_data, val_data = create_gpu_data(
        file_path,
        device,
        batch_size=batch_size,
        num_samples=num_samples,
        feature_mode=feature_mode,
    )
    n_train_batches = (len(train_data) + batch_size - 1) // batch_size
    n_val_batches = (len(val_data) + batch_size - 1) // batch_size

    model = TCNN_lite().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    # OneCycleLR: linear warmup for 30% of steps then cosine decay to zero —
    # smoother than ReduceLROnPlateau and avoids noisy val-triggered LR drops.
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr * 10,
        steps_per_epoch=n_train_batches,
        epochs=epochs,
        pct_start=0.3,
    )

    history = {"train_loss": [], "val_loss": []}
    best_val = float("inf")

    for epoch in range(1, epochs + 1):
        # ── train ──────────────────────────────────────────────────────
        model.train()
        total_train = 0.0
        for x_tcn, x_aug, y in train_data.batches(batch_size):
            optimizer.zero_grad()
            loss = weighted_huber_loss(model(x_tcn, x_aug), y, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            total_train += loss.item()
        train_loss = total_train / n_train_batches

        # ── validate ────────────────────────────────────────────────────
        model.eval()
        total_val = 0.0
        with torch.no_grad():
            for x_tcn, x_aug, y in val_data.batches(batch_size):
                total_val += weighted_huber_loss(model(x_tcn, x_aug), y, device).item()
        val_loss = total_val / n_val_batches

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        print(
            f"Epoch {epoch:>3}/{epochs}  "
            f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
            f"lr={scheduler.get_last_lr()[0]:.2e}"
        )

        torch.save(model.state_dict(), run_dir / f"epoch_{epoch:03d}.pt")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), run_dir / "best_model.pt")

    # ── save training history ───────────────────────────────────────────
    with open(run_dir / "history.json", "w") as fh:
        json.dump(history, fh, indent=2)

    # ── per-target MAE on validation set with best model ───────────────
    model.load_state_dict(torch.load(run_dir / "best_model.pt", map_location=device))
    model.eval()
    all_pred, all_y = [], []
    with torch.no_grad():
        for x_tcn, x_aug, y in val_data.batches(batch_size):
            all_pred.append(model(x_tcn, x_aug).cpu().numpy())
            all_y.append(y.cpu().numpy())
    all_pred = np.concatenate(all_pred)
    all_y = np.concatenate(all_y)
    mae_per_target = np.abs(all_pred - all_y).mean(axis=0).tolist()
    eval_results = {
        "best_val_loss": best_val,
        "mae_per_target": mae_per_target,
        "mae_mean": float(np.mean(mae_per_target)),
    }
    with open(run_dir / "eval_results.json", "w") as fh:
        json.dump(eval_results, fh, indent=2)
    print("\nTCN val MAE per target:")
    for lbl, m in zip(_HORIZON_LABELS, mae_per_target):
        print(f"  {lbl:>7}  {m:.4f}")
    print(f"  {'mean':>7}  {eval_results['mae_mean']:.4f}")

    # ── tree baselines ─────────────────────────────────────────────────
    train_baselines(train_data, val_data, run_dir)

    return model, history, run_dir


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    _file_path = Path(__file__).parent.parent.parent / "data" / "household_clean.csv"
    train(
        str(_file_path),
        model_name="tcnn_lite",
        epochs=50,
        batch_size=128,
        num_samples=200_000,
    )
