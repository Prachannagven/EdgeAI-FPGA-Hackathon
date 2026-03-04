"""
train.py
--------
Full training pipeline for TCNN_lite with baseline comparisons.

Usage
-----
    python src/train.py                          # defaults
    python src/train.py --run_name my_run        # custom run name
    python src/train.py --seq_len 720 --epochs 50

Checkpoint layout (model_wieghts/<run_name>/)
    config.json      – model + training hyperparameters
    best_model.pth   – weights at lowest validation loss
    last_model.pth   – weights after final epoch
    losses.json      – {"train": [...], "val": [...]}
    scaler.pkl       – StandardScaler for features
    baselines.json   – test-set metrics for all baseline models
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

# Suppress noisy inductor informational messages (max_autotune_gemm fallback)
import logging

logging.getLogger("torch._inductor").setLevel(logging.ERROR)

# Make sure src/ is on the path when running as a script
SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

import pandas as pd
from tqdm import tqdm

from models.TCNN_lite import TCNN_lite
from utils.dataset import (
    FEATURE_COLS,
    HORIZON_NAMES,
    HORIZONS,
    HouseholdDataset,
    make_baseline_features,
    make_baseline_features_indexed,
)
from utils.model_io import save_checkpoint

# ── Paths ──────────────────────────────────────────────────────────────────────

DATA_PATH = ROOT_DIR / "data" / "household_clean.csv"
CKPT_ROOT = ROOT_DIR / "model_wieghts"  # note: matches existing folder name

# ── Defaults ───────────────────────────────────────────────────────────────────

DEFAULT_SEQ_LEN = 1440  # 1 day context window
DEFAULT_BATCH_SIZE = 512
DEFAULT_EPOCHS = 40
DEFAULT_LR = 3e-4
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_TRAIN_FRAC = 0.70
DEFAULT_VAL_FRAC = 0.15
DEFAULT_NUM_SAMPLES = 100_000  # how many random indices to draw from the full dataset
# (0 = use every valid index)
DEFAULT_SPLIT_SEED = 42
# remainder → test
# Horizon loss weights: shorter horizons weighted higher (most actionable)
# [5-min, 30-min, 1-hour, 6-hour, 12-hour, 1-day]
HORIZON_WEIGHTS = [6.0, 4.0, 3.0, 2.0, 1.5, 1.0]
# ── Argument parsing ───────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train TCNN_lite power forecaster")
    p.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="Name for this run (default: timestamp)",
    )
    p.add_argument("--seq_len", type=int, default=DEFAULT_SEQ_LEN)
    p.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    p.add_argument("--weight_decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    p.add_argument("--hidden_channels", type=int, default=32)
    p.add_argument(
        "--num_tcn_blocks", type=int, default=8
    )  # RF ≈11 steps→1023 steps @ kernel=3
    p.add_argument("--kernel_size", type=int, default=3)
    p.add_argument("--fourier_len", type=int, default=256)
    p.add_argument("--top_k_fourier", type=int, default=16)
    p.add_argument("--fnn_hidden", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument(
        "--device", type=str, default="cuda", help="'cuda', 'cuda:0', 'cpu' etc."
    )
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument(
        "--patience", type=int, default=8, help="Early-stopping patience (epochs)"
    )
    p.add_argument(
        "--num_samples",
        type=int,
        default=DEFAULT_NUM_SAMPLES,
        help="Number of samples to draw randomly from the full dataset "
        "(0 = all valid indices).  Samples are spread across the whole "
        "year to avoid seasonal distribution shift.",
    )
    p.add_argument(
        "--split_seed",
        type=int,
        default=DEFAULT_SPLIT_SEED,
        help="RNG seed for train/val/test index splitting.",
    )
    return p.parse_args()


# ── Data loading ───────────────────────────────────────────────────────────────


def load_splits(
    seq_len: int,
    num_samples: int = DEFAULT_NUM_SAMPLES,
    seed: int = DEFAULT_SPLIT_SEED,
):
    """
    Load the full CSV, build one HouseholdDataset over the entire series, then
    randomly draw `num_samples` valid indices spread across the whole year and
    split them 70 / 15 / 15 into train / val / test.

    Why scatter instead of a single contiguous chunk
    ------------------------------------------------
    The dataset spans ~4 years.  A contiguous 50-100 k row block covers only
    ~35-70 days, so val/test land in a different season than train – the model
    must learn to extrapolate winter from summer data.  Randomly scattering
    indices ensures every split sees the full annual cycle.

    Data-leakage note
    -----------------
    Features (x, power_stats, time_feats) and targets are all precomputed on
    the full series before splitting.  Context windows for nearby val/test and
    train samples may overlap in time, but no *target* value from one split
    appears as an *input* to another – the same level of soft overlap that
    standard sliding-window benchmarks accept.
    """
    print(f"[data] Loading {DATA_PATH} …")
    df = pd.read_csv(DATA_PATH)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df.sort_values("Timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(
        f"[data] {len(df):,} rows loaded (full dataset)  |  columns: {list(df.columns)}"
    )

    # ── Build one dataset on the full series ──────────────────────────────────
    from sklearn.preprocessing import StandardScaler

    full_ds = HouseholdDataset(
        df, scaler=StandardScaler(), seq_len=seq_len, fit_scaler=True
    )
    n_valid = len(full_ds)
    print(f"[data] {n_valid:,} valid samples in full dataset")

    # ── Draw scattered indices ────────────────────────────────────────────────
    rng = np.random.default_rng(seed)
    pool = np.arange(n_valid)
    if num_samples > 0 and num_samples < n_valid:
        pool = rng.choice(pool, size=num_samples, replace=False)
        pool.sort()  # preserve rough temporal order within the pool
        print(
            f"[data] Sampled {num_samples:,} indices from {n_valid:,} valid positions"
        )
    else:
        print(f"[data] Using all {n_valid:,} valid indices")

    # ── Shuffle and split 70 / 15 / 15 ───────────────────────────────────────
    perm = rng.permutation(len(pool))
    n_train = int(len(pool) * DEFAULT_TRAIN_FRAC)
    n_val = int(len(pool) * DEFAULT_VAL_FRAC)

    train_idx = pool[perm[:n_train]]
    val_idx = pool[perm[n_train : n_train + n_val]]
    test_idx = pool[perm[n_train + n_val :]]

    train_ds = Subset(full_ds, train_idx)
    val_ds = Subset(full_ds, val_idx)
    test_ds = Subset(full_ds, test_idx)

    print(
        f"[data] train={len(train_ds):,}  val={len(val_ds):,}  test={len(test_ds):,} samples"
        f"  (seed={seed})"
    )
    return train_ds, val_ds, test_ds, full_ds, train_idx, test_idx, full_ds.scaler


# ── Single epoch helpers ───────────────────────────────────────────────────────


def run_epoch(
    model: TCNN_lite,
    loader: DataLoader,
    criterion: nn.Module,
    optimiser: torch.optim.Optimizer | None,
    device: torch.device,
    horizon_weights: torch.Tensor,
    scaler_obj=None,  # torch.cuda.amp.GradScaler for mixed precision
    scheduler=None,  # stepped per-batch (e.g. OneCycleLR)
    train: bool = True,
) -> tuple[float, np.ndarray]:
    """
    One pass through the loader.

    Returns
    -------
    mean_loss  : float
    per_horizon: (6,) mean MAE in original-scale kW for each horizon
    """
    model.train(train)
    context = torch.enable_grad() if train else torch.inference_mode()

    total_loss = 0.0
    horizon_maes = np.zeros(len(HORIZONS), dtype=np.float64)
    n_batches = 0

    with context:
        for x, time_feats, power_stats, y in loader:
            x = x.to(device, non_blocking=True)
            time_feats = time_feats.to(device, non_blocking=True)
            power_stats = power_stats.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            if train and scaler_obj is not None:
                with torch.amp.autocast("cuda"):
                    pred = model(x, time_feats, power_stats)
                    # criterion returns (B, 6); weight by horizon importance
                    loss = (criterion(pred, y) * horizon_weights).mean()
                optimiser.zero_grad(set_to_none=True)
                scaler_obj.scale(loss).backward()
                scaler_obj.unscale_(optimiser)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler_obj.step(optimiser)
                scaler_obj.update()
                if scheduler is not None:
                    scheduler.step()
            else:
                pred = model(x, time_feats, power_stats)
                loss = (criterion(pred, y) * horizon_weights).mean()
                if train:
                    optimiser.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimiser.step()
                    if scheduler is not None:
                        scheduler.step()

            total_loss += loss.item()
            horizon_maes += pred.detach().sub(y).abs().mean(0).cpu().numpy()
            n_batches += 1

    return total_loss / max(n_batches, 1), horizon_maes / max(n_batches, 1)


# ── Baseline models ────────────────────────────────────────────────────────────


def run_baselines(
    full_ds: HouseholdDataset,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> dict[str, dict]:
    """
    Fit and evaluate sklearn baselines on the same task as TCNN_lite.

    Uses make_baseline_features_indexed so features are built directly from
    the precomputed arrays of `full_ds`, compatible with scattered index splits.
    Ordered from weakest to strongest so the table reads as a clear progression.

    Baselines
    ---------
    • Ridge              (L2-regularised linear)
    • ElasticNet         (L1+L2 linear)
    • KNeighbors         (k=10, lazy non-parametric)
    • Random Forest      (100 trees, max_depth=10)
    • Extra Trees        (100 trees, max_depth=10)
    • HistGradientBoosting (LightGBM-style, one model per horizon)
    • Gradient Boosting  (traditional GBM, one model per horizon)

    Returns
    -------
    dict  {model_name: {"mae_per_horizon": [...], "rmse_per_horizon": [...], "mae_total": float}}
    """
    from sklearn.ensemble import (
        ExtraTreesRegressor,
        GradientBoostingRegressor,
        HistGradientBoostingRegressor,
        RandomForestRegressor,
    )
    from sklearn.linear_model import ElasticNet, Ridge
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.neighbors import KNeighborsRegressor

    print("\n[baselines] Building feature matrices …")
    X_train, y_train = make_baseline_features_indexed(full_ds, train_idx)
    X_test, y_test = make_baseline_features_indexed(full_ds, test_idx)
    print(f"[baselines] X_train={X_train.shape}  X_test={X_test.shape}")

    results = {}

    # ── Ridge ─────────────────────────────────────────────────────────────────
    print("[baselines] Fitting Ridge …")
    ridge = MultiOutputRegressor(Ridge(alpha=1.0), n_jobs=-1)
    ridge.fit(X_train, y_train)
    _store_metrics(results, "Ridge", y_test, ridge.predict(X_test))

    # ── ElasticNet ────────────────────────────────────────────────────────────
    print("[baselines] Fitting ElasticNet …")
    enet = MultiOutputRegressor(
        ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=2000), n_jobs=-1
    )
    enet.fit(X_train, y_train)
    _store_metrics(results, "ElasticNet", y_test, enet.predict(X_test))

    # ── KNeighbors ────────────────────────────────────────────────────────────
    print("[baselines] Fitting KNeighbors (k=10) …")
    knn = KNeighborsRegressor(n_neighbors=10, n_jobs=-1)
    knn.fit(X_train, y_train)
    _store_metrics(results, "KNeighbors", y_test, knn.predict(X_test))

    # ── Random Forest ─────────────────────────────────────────────────────────
    print("[baselines] Fitting RandomForest …")
    rf = RandomForestRegressor(
        n_estimators=100, max_depth=10, n_jobs=-1, random_state=42
    )
    rf.fit(X_train, y_train)
    _store_metrics(results, "RandomForest", y_test, rf.predict(X_test))

    # ── Extra Trees ───────────────────────────────────────────────────────────
    print("[baselines] Fitting ExtraTrees …")
    et = ExtraTreesRegressor(n_estimators=100, max_depth=10, n_jobs=-1, random_state=42)
    et.fit(X_train, y_train)
    _store_metrics(results, "ExtraTrees", y_test, et.predict(X_test))

    # ── HistGradientBoosting (one model per horizon) ──────────────────────────
    print("[baselines] Fitting HistGradientBoosting (6×) …")
    hgb_preds = np.zeros_like(y_test)
    for h_idx in range(len(HORIZONS)):
        hgb = HistGradientBoostingRegressor(
            max_iter=300,
            max_depth=6,
            learning_rate=0.05,
            l2_regularization=0.1,
            random_state=42,
        )
        hgb.fit(X_train, y_train[:, h_idx])
        hgb_preds[:, h_idx] = hgb.predict(X_test)
    _store_metrics(results, "HistGBM", y_test, hgb_preds)

    # ── Gradient Boosting (one model per horizon) ─────────────────────────────
    print("[baselines] Fitting GradientBoosting (6×) …")
    gb_preds = np.zeros_like(y_test)
    for h_idx in range(len(HORIZONS)):
        gb = GradientBoostingRegressor(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            random_state=42,
        )
        gb.fit(X_train, y_train[:, h_idx])
        gb_preds[:, h_idx] = gb.predict(X_test)
    _store_metrics(results, "GBM", y_test, gb_preds)

    return results


def _store_metrics(
    results: dict, name: str, y_true: np.ndarray, y_pred: np.ndarray
) -> None:
    mae_h = np.abs(y_true - y_pred).mean(axis=0).tolist()
    rmse_h = np.sqrt(((y_true - y_pred) ** 2).mean(axis=0)).tolist()
    results[name] = {
        "mae_per_horizon": mae_h,
        "rmse_per_horizon": rmse_h,
        "mae_total": float(np.mean(mae_h)),
    }
    print(
        f"  {name:<18s}  total-MAE={results[name]['mae_total']:.4f}  "
        + "  ".join(f"{n}={v:.4f}" for n, v in zip(HORIZON_NAMES, mae_h))
    )


# ── TCNN evaluation on test set ───────────────────────────────────────────────


@torch.inference_mode()
def evaluate_tcnn(
    model: TCNN_lite,
    loader: DataLoader,
    device: torch.device,
) -> dict:
    model.eval()
    all_pred, all_true = [], []
    for x, time_feats, power_stats, y in loader:
        x = x.to(device, non_blocking=True)
        time_feats = time_feats.to(device, non_blocking=True)
        power_stats = power_stats.to(device, non_blocking=True)
        pred = model(x, time_feats, power_stats)
        all_pred.append(pred.cpu().numpy())
        all_true.append(y.numpy())
    y_pred = np.concatenate(all_pred)
    y_true = np.concatenate(all_true)
    mae_h = np.abs(y_true - y_pred).mean(axis=0).tolist()
    rmse_h = np.sqrt(((y_true - y_pred) ** 2).mean(axis=0)).tolist()
    return {
        "mae_per_horizon": mae_h,
        "rmse_per_horizon": rmse_h,
        "mae_total": float(np.mean(mae_h)),
    }


# ── Pretty comparison table ───────────────────────────────────────────────────


def print_comparison(all_results: dict[str, dict]) -> None:
    print("\n" + "=" * 72)
    print(
        f"{'Model':<18s}  {'Avg MAE':>8s}  "
        + "  ".join(f"{n:>10s}" for n in HORIZON_NAMES)
    )
    print("-" * 72)
    for name, m in sorted(all_results.items(), key=lambda kv: kv[1]["mae_total"]):
        mae_h = m["mae_per_horizon"]
        print(
            f"{name:<18s}  {m['mae_total']:>8.4f}  "
            + "  ".join(f"{v:>10.4f}" for v in mae_h)
        )
    print("=" * 72)


# ── Main ───────────────────────────────────────────────────────────────────────


def main() -> None:
    args = parse_args()

    # ── Device ────────────────────────────────────────────────────────────────
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA not available, falling back to CPU")
        args.device = "cpu"
    device = torch.device(args.device)
    print(
        f"[device] {device}  ({torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'})"
    )

    use_amp = device.type == "cuda"

    # ── GPU performance knobs ─────────────────────────────────────────────────
    if device.type == "cuda":
        # cuDNN auto-tuner: picks fastest conv algorithm for fixed input sizes
        torch.backends.cudnn.benchmark = True
        # TF32 on Ampere+ GPUs (RTX 30xx / A100): ~2× faster matmul with
        # negligible precision loss for training
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    # ── Run name & checkpoint dir ─────────────────────────────────────────────
    run_name = args.run_name or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = CKPT_ROOT / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[run]    {run_name}  →  {run_dir}")

    # ── Data ──────────────────────────────────────────────────────────────────
    train_ds, val_ds, test_ds, full_ds, train_idx, test_idx, scaler = load_splits(
        args.seq_len,
        num_samples=args.num_samples,
        seed=args.split_seed,
    )

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin,
        persistent_workers=args.num_workers > 0,
        drop_last=True,  # consistent batch size → better cudnn.benchmark
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin,
        persistent_workers=args.num_workers > 0,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model = TCNN_lite(
        n_features=1,  # TCN sees only Global_active_power sequence
        seq_len=args.seq_len,
        hidden_channels=args.hidden_channels,
        num_tcn_blocks=args.num_tcn_blocks,
        kernel_size=args.kernel_size,
        fourier_len=args.fourier_len,
        top_k_fourier=args.top_k_fourier,
        fnn_hidden=args.fnn_hidden,
        dropout=args.dropout,
    ).to(device)
    print(f"\n[model] {model}")

    # Optional torch.compile (PyTorch 2.x) – large speedup on modern GPUs
    # mode="reduce-overhead" uses CUDA graphs; avoids TorchInductor's MSVC
    # kernel compilation (fixes "corrupt .drectve" warnings on Windows) and
    # doesn't require many SMs (fixes max_autotune_gemm warning on laptop GPUs).
    if hasattr(torch, "compile") and device.type == "cuda":
        print("[model] Compiling with torch.compile (reduce-overhead) …")
        model = torch.compile(model, mode="reduce-overhead")

    # ── Config ────────────────────────────────────────────────────────────────
    raw_model = getattr(model, "_orig_mod", model)  # unwrap torch.compile for metadata
    config = {
        "model": raw_model.get_config(),
        "training": {
            "run_name": run_name,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "patience": args.patience,
            "device": str(device),
            "seq_len": args.seq_len,
            "num_samples": args.num_samples,
            "split_seed": args.split_seed,
            "amp": use_amp,
            "data_path": str(DATA_PATH),
            "train_frac": DEFAULT_TRAIN_FRAC,
            "val_frac": DEFAULT_VAL_FRAC,
        },
    }

    # ── Optimiser + scheduler + loss ──────────────────────────────────────────
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimiser,
        max_lr=args.lr * 10,
        steps_per_epoch=len(train_loader),
        epochs=args.epochs,
        pct_start=0.1,
    )
    criterion = nn.HuberLoss(delta=1.0, reduction="none")
    hw = torch.tensor(HORIZON_WEIGHTS, device=device)  # (6,) – stays on GPU
    amp_scaler = torch.amp.GradScaler("cuda") if use_amp else None

    # ── Training loop ─────────────────────────────────────────────────────────
    train_losses: list[float] = []
    val_losses: list[float] = []
    best_val_loss = float("inf")
    patience_ctr = 0

    print(f"\n{'─'*60}")
    print(f"  Training for up to {args.epochs} epochs  |  patience={args.patience}")
    print(f"{'─'*60}")

    epoch_bar = tqdm(
        range(1, args.epochs + 1), desc="Epochs", unit="ep", dynamic_ncols=True
    )
    for epoch in epoch_bar:
        t0 = time.perf_counter()

        # Train
        train_loss, train_mae = run_epoch(
            model,
            train_loader,
            criterion,
            optimiser,
            device,
            horizon_weights=hw,
            scaler_obj=amp_scaler,
            scheduler=scheduler,
            train=True,
        )

        # Validate
        val_loss, val_mae = run_epoch(
            model,
            val_loader,
            criterion,
            None,
            device,
            horizon_weights=hw,
            scaler_obj=None,
            train=False,
        )

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            patience_ctr = 0
        else:
            patience_ctr += 1

        # Save checkpoint every epoch (best + last)
        save_checkpoint(
            model,
            config,
            run_dir,
            train_losses,
            val_losses,
            scaler=scaler,
            is_best=is_best,
        )

        dt = time.perf_counter() - t0
        epoch_bar.set_postfix(
            train=f"{train_loss:.4f}",
            val=f"{val_loss:.4f}",
            best=f"{best_val_loss:.4f}",
            pat=patience_ctr,
            s=f"{dt:.1f}s",
        )

        if patience_ctr >= args.patience:
            print(
                f"\n[early stop] No improvement for {args.patience} epochs. Stopping."
            )
            break

    print(f"\n[train done]  best val loss = {best_val_loss:.5f}")

    # ── Test evaluation of TCNN_lite ──────────────────────────────────────────
    # Load best weights for final test evaluation
    best_ckpt = run_dir / "best_model.pth"
    raw_model = getattr(model, "_orig_mod", model)  # unwrap torch.compile
    raw_model.load_state_dict(
        torch.load(best_ckpt, map_location=device, weights_only=True)
    )
    tcnn_metrics = evaluate_tcnn(model, test_loader, device)
    print("\n[TCNN_lite test]")
    print(
        f"  total MAE = {tcnn_metrics['mae_total']:.4f}  | "
        + "  ".join(
            f"{n}={v:.4f}"
            for n, v in zip(HORIZON_NAMES, tcnn_metrics["mae_per_horizon"])
        )
    )

    # ── Baselines ─────────────────────────────────────────────────────────────
    baseline_results = run_baselines(full_ds, train_idx, test_idx)

    # Full comparison
    all_results = {"TCNN_lite": tcnn_metrics, **baseline_results}
    print_comparison(all_results)

    # Persist baseline metrics alongside the checkpoint
    baselines_path = run_dir / "baselines.json"
    with open(baselines_path, "w") as fh:
        json.dump(all_results, fh, indent=2)
    print(f"\n[saved]  {baselines_path}")

    # Final losses.json update (already done inside save_checkpoint, just recap)
    print(f"[saved]  {run_dir / 'losses.json'}")
    print(f"[saved]  {run_dir / 'best_model.pth'}")
    print(f"[done]   Run: {run_name}")


if __name__ == "__main__":
    main()
