"""
train_aug.py
------------
Training pipeline for the HybridForecaster (LightTCN + tree ensembles).

What this does differently from train.py
-----------------------------------------
• Trains LightTCN whose trunk now receives ALL 42 aug features (rolling stats,
      autocorr, range, EMA — no FFT) in addition to TCN pool output.
• After neural training, fits one HistGBM ensemble:
      tree_aug   – 42 aug features + 64 TCN repr = 106 features
• Optionally fits per-horizon blend weights on the val set (--fit_blend).
• Evaluates and prints per-horizon MAE for each component and the final blend.
• Saves the full HybridForecaster (neural + trees + blend weights) to:
      model_wieghts/<run_name>/hybrid.pkl

Usage
-----
    python src/train_aug.py
    python src/train_aug.py --epochs 60 --fit_blend
    python src/train_aug.py --run_name my_hybrid --batch_size 256
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import logging
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

logging.getLogger("torch._inductor").setLevel(logging.ERROR)

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

import pandas as pd
from tqdm import tqdm

from models.tcn_aug import (
    SEQ_LEN,
    HORIZONS,
    HORIZON_NAMES,
    LightTCN,
    AugFeatureBuilder,
    HybridForecaster,
)
from utils.dataset import HouseholdDataset, make_baseline_features_indexed
from torch.utils.data import Dataset


# ── AugDataset wrapper ────────────────────────────────────────────────────────


class AugDataset(Dataset):
    """
    Wraps a Subset of HouseholdDataset and replaces the (time_feats, power_stats)
    fields with a precomputed aug_feats tensor.  Returns (x, aug, y).

    Parameters
    ----------
    base_subset     : Subset(full_ds, indices)
    aug_feats_all   : (len(full_ds), N_AUG_FEATURES) float32 array - all valid
    subset_indices  : 1-D array of dataset-level indices (e.g., train_idx)
    """

    def __init__(self, base_subset, aug_feats_all: np.ndarray, subset_indices: np.ndarray):
        self.base = base_subset
        self.aug_feats_all = aug_feats_all
        self.indices = subset_indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i):
        x, _, _, y = self.base[i]
        aug = torch.from_numpy(self.aug_feats_all[self.indices[i]].copy())
        return x, aug, y


class GPUTensorLoader:
    """
    Stores entire split (x, aug, y) as contiguous GPU tensors and iterates
    over shuffled mini-batches with zero Python/DataLoader overhead.

    For a 37K-param model the GPU executes a batch in ~0.3 ms;
    standard multiprocess DataLoader on Windows adds ~5-10 ms per batch.
    Pre-loading the ~24 MB dataset onto VRAM eliminates this bottleneck
    and typically gives 8-15x higher GPU utilisation.

    Parameters
    ----------
    full_ds        : HouseholdDataset
    indices        : dataset-level indices for this split
    aug_feats_all  : (len(full_ds), N_AUG_FEATURES) float32 numpy array
    batch_size     : mini-batch size
    shuffle        : shuffle every epoch
    drop_last      : drop the last incomplete batch
    device         : target device (should be CUDA)
    """

    def __init__(
        self,
        full_ds,
        indices: np.ndarray,
        aug_feats_all: np.ndarray,
        batch_size: int,
        shuffle: bool,
        drop_last: bool,
        device: torch.device,
    ):
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.device = device
        N = len(indices)

        # Build x: (N, seq_len, 1)  — pull power windows directly from numpy
        abs_idx = indices + full_ds.start  # absolute row indices
        seq_len = full_ds.seq_len if hasattr(full_ds, "seq_len") else 50
        x_np = np.stack(
            [full_ds.power_seq[i - seq_len : i] for i in abs_idx], axis=0
        ).astype(np.float32)[:, :, np.newaxis]  # (N, seq_len, 1)

        # Aug features for this split
        aug_np = aug_feats_all[indices].astype(np.float32)  # (N, 42)

        # Targets
        y_np = full_ds.targets[abs_idx].astype(np.float32)  # (N, 6)

        self.x   = torch.from_numpy(x_np).to(device)
        self.aug = torch.from_numpy(aug_np).to(device)
        self.y   = torch.from_numpy(y_np).to(device)
        self.N   = N

    def __len__(self) -> int:
        if self.drop_last:
            return self.N // self.batch_size
        return (self.N + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        perm = torch.randperm(self.N, device=self.device) if self.shuffle else torch.arange(self.N, device=self.device)
        n_batches = len(self)
        for i in range(n_batches):
            idx = perm[i * self.batch_size : (i + 1) * self.batch_size]
            yield self.x[idx], self.aug[idx], self.y[idx]

# ── Paths & defaults ──────────────────────────────────────────────────────────

DATA_PATH = ROOT_DIR / "data" / "household_clean.csv"
CKPT_ROOT = ROOT_DIR / "model_wieghts"

DEFAULT_BATCH_SIZE = 512
DEFAULT_EPOCHS = 40
DEFAULT_LR = 3e-4
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_TRAIN_FRAC = 0.70
DEFAULT_VAL_FRAC = 0.15
DEFAULT_NUM_SAMPLES = 100_000
DEFAULT_SPLIT_SEED = 42

# Shorter horizons weighted higher — most actionable for household use
HORIZON_WEIGHTS = [6.0, 4.0, 3.0, 2.0, 1.5, 1.0]


# ── Args ──────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train HybridForecaster (LightTCN + trees)")
    p.add_argument("--run_name", type=str, default=None)
    p.add_argument(
        "--seq_len",
        type=int,
        default=SEQ_LEN,
        help=f"TCN sequence length (default: {SEQ_LEN})",
    )
    p.add_argument("--hidden", type=int, default=16)
    p.add_argument("--num_blocks", type=int, default=3)
    p.add_argument("--repr_dim", type=int, default=64)
    p.add_argument("--fnn_hidden", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    p.add_argument("--weight_decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--num_samples", type=int, default=DEFAULT_NUM_SAMPLES)
    p.add_argument("--split_seed", type=int, default=DEFAULT_SPLIT_SEED)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--amp", action="store_true", default=True)
    return p.parse_args()


# ── Data loading ──────────────────────────────────────────────────────────────


def load_splits(seq_len: int, num_samples: int, seed: int):
    print(f"[data] Loading {DATA_PATH} …")
    df = pd.read_csv(DATA_PATH)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df.sort_values("Timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"[data] {len(df):,} rows loaded")

    from sklearn.preprocessing import StandardScaler

    full_ds = HouseholdDataset(
        df, scaler=StandardScaler(), seq_len=seq_len, fit_scaler=True
    )
    n_valid = len(full_ds)
    print(f"[data] {n_valid:,} valid samples")

    rng = np.random.default_rng(seed)
    pool = np.arange(n_valid)
    if 0 < num_samples < n_valid:
        pool = rng.choice(pool, size=num_samples, replace=False)
        pool.sort()
        print(f"[data] Sampled {num_samples:,} indices from {n_valid:,}")

    perm = rng.permutation(len(pool))
    n_train = int(len(pool) * DEFAULT_TRAIN_FRAC)
    n_val = int(len(pool) * DEFAULT_VAL_FRAC)

    train_idx = pool[perm[:n_train]]
    val_idx = pool[perm[n_train : n_train + n_val]]
    test_idx = pool[perm[n_train + n_val :]]

    print(
        f"[data] train={len(train_idx):,}  val={len(val_idx):,}  test={len(test_idx):,}  (seed={seed})"
    )

    train_ds = Subset(full_ds, train_idx)
    val_ds = Subset(full_ds, val_idx)
    test_ds = Subset(full_ds, test_idx)
    return (
        train_ds,
        val_ds,
        test_ds,
        full_ds,
        train_idx,
        val_idx,
        test_idx,
        full_ds.scaler,
    )


# ── Training / eval loops (identical signature to train.py) ──────────────────


def run_epoch(
    model,
    loader,
    criterion,
    optimiser,
    device,
    hw_tensor,
    amp_scaler=None,
    scheduler=None,
    train: bool = True,
) -> float:
    model.train(train)
    ctx = torch.enable_grad() if train else torch.inference_mode()
    total, n = 0.0, 0
    with ctx:
        for x, aug, y in loader:  # AugDataset yields (x, aug, y)
            x = x.to(device, non_blocking=True)
            aug = aug.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if train and amp_scaler is not None:
                with torch.amp.autocast("cuda"):
                    pred, _ = model(x, aug)  # LightTCN(x, aug_feats)
                    loss = (criterion(pred, y) * hw_tensor).mean()
                optimiser.zero_grad(set_to_none=True)
                amp_scaler.scale(loss).backward()
                amp_scaler.unscale_(optimiser)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                amp_scaler.step(optimiser)
                amp_scaler.update()
                if scheduler:
                    scheduler.step()
            else:
                pred, _ = model(x, aug)
                loss = (criterion(pred, y) * hw_tensor).mean()
                if train:
                    optimiser.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimiser.step()
                    if scheduler:
                        scheduler.step()
            total += loss.item()
            n += 1
    return total / max(n, 1)


@torch.inference_mode()
def evaluate(model, loader, device) -> dict:
    model.eval()
    preds, trues = [], []
    for x, aug, y in loader:  # AugDataset yields (x, aug, y)
        p, _ = model(
            x.to(device, non_blocking=True),
            aug.to(device, non_blocking=True),
        )
        preds.append(p.cpu().numpy())
        trues.append(y.cpu().numpy())
    yp = np.concatenate(preds)
    yt = np.concatenate(trues)
    mae_h = np.abs(yt - yp).mean(axis=0).tolist()
    rmse_h = np.sqrt(((yt - yp) ** 2).mean(axis=0)).tolist()
    return {
        "mae_per_horizon": mae_h,
        "rmse_per_horizon": rmse_h,
        "mae_total": float(np.mean(mae_h)),
    }


# ── helpers ───────────────────────────────────────────────────────────────────


def store_metrics(results, name, y_true, y_pred):
    mae_h = np.abs(y_true - y_pred).mean(axis=0).tolist()
    rmse_h = np.sqrt(((y_true - y_pred) ** 2).mean(axis=0)).tolist()
    results[name] = {
        "mae_per_horizon": mae_h,
        "rmse_per_horizon": rmse_h,
        "mae_total": float(np.mean(mae_h)),
    }
    print(
        f"  {name:<22s}  avg={results[name]['mae_total']:.4f}  "
        + "  ".join(f"{n}={v:.4f}" for n, v in zip(HORIZON_NAMES, mae_h))
    )


def _save(model, path: Path) -> None:
    """Save unwrapped state_dict (handles torch.compile wrapper)."""
    raw = getattr(model, "_orig_mod", model)
    torch.save(raw.state_dict(), path)


def print_table(results: dict):
    names = list(results.keys())
    sorted_names = sorted(names, key=lambda n: results[n]["mae_total"])
    header = f"  {'Model':<22s}  {'Avg MAE':>8s}  " + "  ".join(
        f"{n:>8s}" for n in HORIZON_NAMES
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for name in sorted_names:
        r = results[name]
        row = f"  {name:<22s}  {r['mae_total']:>8.4f}  " + "  ".join(
            f"{v:>8.4f}" for v in r["mae_per_horizon"]
        )
        print(row)
    print("=" * len(header))


# ── Main ──────────────────────────────────────────────────────────────────────


def main():
    args = parse_args()

    # ── Device ────────────────────────────────────────────────────────────────
    if args.device == "cuda" and not torch.cuda.is_available():
        print("[device] CUDA not available, falling back to CPU")
        args.device = "cpu"
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(
        f"[device] {device}  ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})"
    )

    # ── Run dir ───────────────────────────────────────────────────────────────
    run_name = args.run_name or f"hybrid_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = CKPT_ROOT / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[run]    {run_name}  →  {run_dir}")

    # ── Data ──────────────────────────────────────────────────────────────────
    train_ds, val_ds, test_ds, full_ds, train_idx, val_idx, test_idx, scaler = (
        load_splits(args.seq_len, args.num_samples, args.split_seed)
    )

    # ── Build AugFeatureBuilder & precompute BEFORE training ─────────────────
    # The LightTCN trunk now receives aug_feats at every training step.
    feat_builder = AugFeatureBuilder(full_ds, verbose=True)
    print("[aug] Precomputing aug features for all valid samples ...")
    all_aug_feats = feat_builder.build(np.arange(len(full_ds)))  # (N_valid, 42)
    print(f"[aug] all_aug_feats: {all_aug_feats.shape}  dtype={all_aug_feats.dtype}")

    # ── Wrap splits in AugDataset (yields x, aug, y instead of x, tf, ps, y) ─
    train_aug_ds = AugDataset(train_ds, all_aug_feats, train_idx)
    val_aug_ds   = AugDataset(val_ds,   all_aug_feats, val_idx)
    test_aug_ds  = AugDataset(test_ds,  all_aug_feats, test_idx)

    loader_kw = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )

    if device.type == "cuda":
        print("[loader] CUDA detected — preloading all splits onto GPU (GPUTensorLoader)")
        train_loader = GPUTensorLoader(
            full_ds, train_idx, all_aug_feats, args.batch_size,
            shuffle=True, drop_last=True, device=device,
        )
        val_loader = GPUTensorLoader(
            full_ds, val_idx, all_aug_feats, args.batch_size,
            shuffle=False, drop_last=False, device=device,
        )
        test_loader = GPUTensorLoader(
            full_ds, test_idx, all_aug_feats, args.batch_size,
            shuffle=False, drop_last=False, device=device,
        )
    else:
        train_loader = DataLoader(train_aug_ds, shuffle=True, drop_last=True, **loader_kw)
        val_loader   = DataLoader(val_aug_ds,   shuffle=False, **loader_kw)
        test_loader  = DataLoader(test_aug_ds,  shuffle=False, **loader_kw)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = LightTCN(
        seq_len=args.seq_len,
        hidden=args.hidden,
        num_blocks=args.num_blocks,
        repr_dim=args.repr_dim,
        fnn_hidden=args.fnn_hidden,
        dropout=args.dropout,
    ).to(device)
    print(f"\n[model] {model}")

    raw_model = model  # LightTCN is not compiled (small enough for CUDA graphs)
    if hasattr(torch, "compile") and device.type == "cuda":
        print("[model] Compiling with torch.compile (reduce-overhead) …")
        model = torch.compile(model, mode="reduce-overhead")

    # ── Training setup ────────────────────────────────────────────────────────
    criterion = nn.HuberLoss(reduction="none", delta=1.0)
    hw_tensor = torch.tensor(HORIZON_WEIGHTS, device=device) / sum(HORIZON_WEIGHTS)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimiser,
        max_lr=args.lr,
        steps_per_epoch=len(train_loader),
        epochs=args.epochs,
    )
    amp_scaler = (
        torch.amp.GradScaler("cuda") if (device.type == "cuda" and args.amp) else None
    )

    # ── Save training config ──────────────────────────────────────────────────
    config = {
        "model": raw_model.get_config(),
        "training": vars(args) | {"run_name": run_name},
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    # ── Neural training loop ──────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print(
        f"  Neural training for up to {args.epochs} epochs  |  patience={args.patience}"
    )
    print(f"{'─'*60}")

    best_val, patience_ctr = float("inf"), 0
    train_losses, val_losses = [], []

    pbar = tqdm(range(args.epochs), unit="ep")
    for epoch in pbar:
        t0 = time.time()
        train_loss = run_epoch(
            model,
            train_loader,
            criterion,
            optimiser,
            device,
            hw_tensor,
            amp_scaler,
            scheduler,
            train=True,
        )
        val_loss = run_epoch(
            model,
            val_loader,
            criterion,
            None,
            device,
            hw_tensor,
            train=False,
        )
        elapsed = time.time() - t0
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        pbar.set_postfix(
            best=f"{best_val:.4f}",
            pat=patience_ctr,
            s=f"{elapsed:.1f}s",
            train=f"{train_loss:.4f}",
            val=f"{val_loss:.4f}",
        )

        if val_loss < best_val:
            best_val = val_loss
            patience_ctr = 0
            _save(model, run_dir / "best_model.pth")
        else:
            patience_ctr += 1
            if patience_ctr >= args.patience:
                print(
                    f"\n[train] Early stop at epoch {epoch+1}  (best val={best_val:.5f})"
                )
                break

    _save(model, run_dir / "last_model.pth")
    (run_dir / "losses.json").write_text(
        json.dumps({"train": train_losses, "val": val_losses}, indent=2)
    )
    print(f"\n[train] Best val loss: {best_val:.5f}")

    # Reload best weights for evaluation
    raw_model.load_state_dict(
        torch.load(run_dir / "best_model.pth", map_location=device, weights_only=True)
    )
    raw_model.to(device)
    # Use raw_model for everything from here (trees, evaluate)
    model = raw_model

    # ── Neural-only test evaluation ─────────────────────────────────────────────
    print("\n[eval] Neural-only test metrics:")
    neural_metrics = evaluate(model, test_loader, device)
    store_metrics(
        {}, "LightTCN_neural", *_pred_true_from_loader(model, test_loader, device)
    )

    # ── Fit tree ensemble ─────────────────────────────────────────────────────
    hf = HybridForecaster(model)
    hf.fit_trees(feat_builder, full_ds, train_idx, all_aug_feats[train_idx], device=device)

    # ── Evaluate all components on test set ──────────────────────────────
    X_test_aug = all_aug_feats[test_idx]   # (N_test, 42) - already precomputed
    y_test = feat_builder.build_y(test_idx)  # (N_test, 6)

    print("[eval] Extracting test TCN repr ...")
    R_test = hf._extract_repr(full_ds, test_idx, X_test_aug, device)
    X_test_taug = np.concatenate([X_test_aug, R_test], axis=1)  # (N_test, 106)

    results = {}

    # Neural-only
    pred_n = _pred_n_np(model, full_ds, test_idx, all_aug_feats[test_idx], device)
    store_metrics(results, "LightTCN (neural)", y_test, pred_n)

    # tree_aug (42 aug feats + 64 TCN repr = 106 features)
    pred_a = np.stack([hf.tree_aug[h].predict(X_test_taug) for h in range(6)], axis=1)
    store_metrics(results, "tree_aug (aug+repr)", y_test, pred_a)

    print_table(results)
    # ── Sklearn baselines ──────────────────────────────────────────────────────────
    print("\n[baselines] Fitting sklearn baselines on same train/test split …")
    X_bl_train, y_bl_train = make_baseline_features_indexed(full_ds, train_idx)
    X_bl_test, y_bl_test = make_baseline_features_indexed(full_ds, test_idx)
    print(f"[baselines] X_train={X_bl_train.shape}  X_test={X_bl_test.shape}")

    from sklearn.ensemble import (
        ExtraTreesRegressor,
        HistGradientBoostingRegressor,
        RandomForestRegressor,
    )
    from sklearn.linear_model import ElasticNet, Ridge
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.neighbors import KNeighborsRegressor

    # Persistence – repeat current normalised power value for all horizons
    rows_test = np.asarray(test_idx, dtype=np.intp) + full_ds.start
    current = full_ds.power_seq[rows_test].reshape(-1, 1).repeat(6, axis=1)
    store_metrics(results, "Persistence", y_bl_test, current)

    # tree_plain — HistGBM on aug features only (no TCN repr); shows value of repr
    print("[baselines] Fitting tree_plain (aug feats only, no repr) (6x) …")
    hgb_kw = dict(max_iter=300, max_depth=6, learning_rate=0.05, l2_regularization=0.1, random_state=42)
    plain_preds = np.zeros_like(y_test)
    y_train_full = feat_builder.build_y(train_idx)
    for h in range(6):
        plain_preds[:, h] = HistGradientBoostingRegressor(**hgb_kw).fit(
            all_aug_feats[train_idx], y_train_full[:, h]
        ).predict(X_test_aug)
    store_metrics(results, "tree_plain (aug only)", y_test, plain_preds)

    print("[baselines] Fitting Ridge …")
    store_metrics(
        results,
        "Ridge",
        y_bl_test,
        MultiOutputRegressor(Ridge(alpha=1.0), n_jobs=-1)
        .fit(X_bl_train, y_bl_train)
        .predict(X_bl_test),
    )

    print("[baselines] Fitting ElasticNet …")
    store_metrics(
        results,
        "ElasticNet",
        y_bl_test,
        MultiOutputRegressor(
            ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=2000), n_jobs=-1
        )
        .fit(X_bl_train, y_bl_train)
        .predict(X_bl_test),
    )

    print("[baselines] Fitting KNeighbors (k=10) …")
    store_metrics(
        results,
        "KNeighbors",
        y_bl_test,
        KNeighborsRegressor(n_neighbors=10, n_jobs=-1)
        .fit(X_bl_train, y_bl_train)
        .predict(X_bl_test),
    )

    print("[baselines] Fitting RandomForest …")
    store_metrics(
        results,
        "RandomForest",
        y_bl_test,
        RandomForestRegressor(
            n_estimators=100, max_depth=10, n_jobs=-1, random_state=42
        )
        .fit(X_bl_train, y_bl_train)
        .predict(X_bl_test),
    )

    print("[baselines] Fitting ExtraTrees …")
    store_metrics(
        results,
        "ExtraTrees",
        y_bl_test,
        ExtraTreesRegressor(n_estimators=100, max_depth=10, n_jobs=-1, random_state=42)
        .fit(X_bl_train, y_bl_train)
        .predict(X_bl_test),
    )

    # ── Save model early — before optional baselines ─────────────────────────
    hf.save(run_dir / "hybrid.pkl")
    (run_dir / "eval_results.json").write_text(json.dumps(results, indent=2))
    print(f"\n[done] Model saved to {run_dir}")

    print_table(results)


# ── Helpers for extracting numpy predictions ──────────────────────────────────


@torch.inference_mode()
def _pred_true_from_loader(model, loader, device):
    model.eval()
    preds, trues = [], []
    for x, aug, y in loader:  # AugDataset yields (x, aug, y)
        p, _ = model(x.to(device), aug.to(device))
        preds.append(p.cpu().numpy())
        trues.append(y.cpu().numpy())
    return np.concatenate(preds), np.concatenate(trues)


@torch.inference_mode()
def _pred_n_np(model, full_ds, indices, aug_feats_np: np.ndarray, device, batch_size=2048) -> np.ndarray:
    """Neural predictions for arbitrary ds indices, returns (N, 6).

    aug_feats_np: (len(indices), N_AUG_FEATURES) - already indexed for `indices`
    """
    model.eval()
    # Build x tensor directly from numpy — avoids slow per-sample __getitem__ loop
    abs_idx = np.asarray(indices) + full_ds.start
    seq_len = full_ds.seq_len if hasattr(full_ds, "seq_len") else 50
    x_np = np.stack(
        [full_ds.power_seq[i - seq_len : i] for i in abs_idx], axis=0
    ).astype(np.float32)[:, :, np.newaxis]  # (N, seq_len, 1)
    x_t   = torch.from_numpy(x_np)
    aug_t = torch.from_numpy(aug_feats_np.astype(np.float32))

    out = []
    for bi in range(0, len(indices), batch_size):
        sl = slice(bi, min(bi + batch_size, len(indices)))
        p, _ = model(x_t[sl].to(device), aug_t[sl].to(device))
        out.append(p.cpu().numpy())
    return np.concatenate(out)


if __name__ == "__main__":
    main()
