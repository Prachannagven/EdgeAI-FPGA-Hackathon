"""
train_aug.py
------------
Training pipeline for the HybridForecaster (LightTCN + tree ensembles).

What this does differently from train.py
-----------------------------------------
• Uses LightTCN (seq_len=50, 16 hidden, 3 blocks) instead of TCNN_lite.
• After the neural training phase, builds AugFeatureBuilder and fits two
  HistGBM tree ensembles:
      tree_plain  – 56 rich aggregate features
      tree_aug    – 56 aggregate + 64 TCN repr = 120 features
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
    p.add_argument(
        "--fit_blend",
        action="store_true",
        help="Fit per-horizon blend weights on val set after tree training.",
    )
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
        for x, tf, ps, y in loader:
            x = x.to(device, non_blocking=True)
            tf = tf.to(device, non_blocking=True)
            ps = ps.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if train and amp_scaler is not None:
                with torch.amp.autocast("cuda"):
                    pred, _ = model(x, tf, ps)  # LightTCN returns (pred, repr)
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
                pred, _ = model(x, tf, ps)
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
    for x, tf, ps, y in loader:
        p, _ = model(
            x.to(device, non_blocking=True),
            tf.to(device, non_blocking=True),
            ps.to(device, non_blocking=True),
        )
        preds.append(p.cpu().numpy())
        trues.append(y.numpy())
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

    loader_kw = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kw)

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

    # ── Neural-only test evaluation ───────────────────────────────────────────
    print("\n[eval] Neural-only test metrics:")
    neural_metrics = evaluate(model, test_loader, device)
    store_metrics(
        {}, "LightTCN_neural", *_pred_true_from_loader(model, test_loader, device)
    )

    # ── Build AugFeatureBuilder + fit trees ───────────────────────────────────
    feat_builder = AugFeatureBuilder(full_ds, verbose=True)
    hf = HybridForecaster(model)
    hf.fit_trees(feat_builder, full_ds, train_idx, device=device)

    if args.fit_blend:
        hf.fit_blend_weights(feat_builder, full_ds, val_idx, device=device)

    # ── Evaluate all components on test set ───────────────────────────────────
    print("\n[eval] Building test aug features …")
    X_test_aug = feat_builder.build(test_idx)  # (N_test, 56)
    y_test = feat_builder.build_y(test_idx)  # (N_test, 6)

    print("[eval] Extracting test TCN repr …")
    R_test = hf._extract_repr(full_ds, test_idx, device)
    X_test_taug = np.concatenate([X_test_aug, R_test], axis=1)

    results = {}

    # Neural-only
    pred_n = _pred_n_np(model, full_ds, test_idx, device)
    store_metrics(results, "LightTCN (neural)", y_test, pred_n)

    # tree_plain
    pred_p = np.stack([hf.tree_plain[h].predict(X_test_aug) for h in range(6)], axis=1)
    store_metrics(results, "tree_plain (56 feats)", y_test, pred_p)

    # tree_aug (56 + repr)
    pred_a = np.stack([hf.tree_aug[h].predict(X_test_taug) for h in range(6)], axis=1)
    store_metrics(results, "tree_aug  (56+repr)", y_test, pred_a)

    # Hybrid blend
    out = np.zeros_like(y_test)
    for h in range(6):
        w = hf.blend_w[h]
        out[:, h] = w[0] * pred_n[:, h] + w[1] * pred_p[:, h] + w[2] * pred_a[:, h]
    store_metrics(results, "Hybrid (blend)", y_test, out)

    print_table(results)
    # ── Sklearn baselines ──────────────────────────────────────────────────────────
    print("\n[baselines] Fitting sklearn baselines on same train/test split …")
    X_bl_train, y_bl_train = make_baseline_features_indexed(full_ds, train_idx)
    X_bl_test, y_bl_test = make_baseline_features_indexed(full_ds, test_idx)
    print(f"[baselines] X_train={X_bl_train.shape}  X_test={X_bl_test.shape}")

    from sklearn.ensemble import (
        ExtraTreesRegressor,
        GradientBoostingRegressor,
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

    print("[baselines] Fitting HistGBM (6×) …")
    hgb_preds = np.zeros_like(y_bl_test)
    for h in range(6):
        hgb_preds[:, h] = (
            HistGradientBoostingRegressor(
                max_iter=300,
                max_depth=6,
                learning_rate=0.05,
                l2_regularization=0.1,
                random_state=42,
            )
            .fit(X_bl_train, y_bl_train[:, h])
            .predict(X_bl_test)
        )
    store_metrics(results, "HistGBM", y_bl_test, hgb_preds)

    print("[baselines] Fitting GBM (6×) …")
    gbm_preds = np.zeros_like(y_bl_test)
    for h in range(6):
        gbm_preds[:, h] = (
            GradientBoostingRegressor(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                random_state=42,
            )
            .fit(X_bl_train, y_bl_train[:, h])
            .predict(X_bl_test)
        )
    store_metrics(results, "GBM", y_bl_test, gbm_preds)

    print_table(results)
    # ── Save ──────────────────────────────────────────────────────────────────
    hf.save(run_dir / "hybrid.pkl")
    (run_dir / "eval_results.json").write_text(json.dumps(results, indent=2))
    print(f"\n[done] Results saved to {run_dir}")


# ── Helpers for extracting numpy predictions ──────────────────────────────────


@torch.inference_mode()
def _pred_true_from_loader(model, loader, device):
    model.eval()
    preds, trues = [], []
    for x, tf, ps, y in loader:
        p, _ = model(x.to(device), tf.to(device), ps.to(device))
        preds.append(p.cpu().numpy())
        trues.append(y.numpy())
    return np.concatenate(preds), np.concatenate(trues)


@torch.inference_mode()
def _pred_n_np(model, ds, indices, device, batch_size=1024) -> np.ndarray:
    """Neural predictions for arbitrary ds indices, returns (N, 6)."""
    from torch.utils.data import DataLoader, Subset

    model.eval()
    loader = DataLoader(
        Subset(ds, indices), batch_size=batch_size, shuffle=False, num_workers=0
    )
    out = []
    for x, tf, ps, _ in loader:
        p, _ = model(x.to(device), tf.to(device), ps.to(device))
        out.append(p.cpu().numpy())
    return np.concatenate(out)


if __name__ == "__main__":
    main()
