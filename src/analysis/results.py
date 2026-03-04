"""
results.py
----------
Visualise and print training results for TCNN_lite or HybridForecaster runs.

Usage
-----
    python src/analysis/results.py <run_name>
    python src/analysis/results.py run_20260303_184855
    python src/analysis/results.py hybrid_20260304_160635
    python src/analysis/results.py hybrid_20260304_160635 --baselines
    python src/analysis/results.py dev_50k           # works on old runs too

Produces
--------
    1. Loss curve  (train vs val, per epoch)
    2. Per-horizon MAE bar chart (all models)
    3. Per-horizon RMSE bar chart (all models)
    4. Console summary table

Flags
-----
    --baselines   Rebuild the train/test split from config.json and fit the
                  standard sklearn baselines (Persistence, Ridge, ElasticNet,
                  KNeighbors, RandomForest, ExtraTrees, HistGBM, GBM) so they
                  appear alongside the model results in the charts and table.
                  Useful for hybrid runs that don't already contain baselines.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# ── Paths ──────────────────────────────────────────────────────────────────────

SRC_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = SRC_DIR.parent
DATA_PATH = ROOT_DIR / "data" / "household_clean.csv"

# Make sure src/ is on the path so utils.dataset is importable
sys.path.insert(0, str(SRC_DIR))
CKPT_ROOT = ROOT_DIR / "model_wieghts"

HORIZON_NAMES = ["5-min", "30-min", "1-hour", "6-hour", "12-hour", "1-day"]

# Colour palette: TCNN_lite gets a distinctive colour; baselines share a ramp
MODEL_COLOURS = {
    "TCNN_lite": "#e63946",  # vivid red
    "Persistence": "#adb5bd",
    "Ridge": "#4cc9f0",
    "ElasticNet": "#90e0ef",
    "KNeighbors": "#caf0f8",
    "ExtraTrees": "#4361ee",
    "RandomForest": "#7209b7",
    "GBM": "#f77f00",
    "HistGBM": "#ffd166",
    # Hybrid / LightTCN models (from train_aug.py)
    "LightTCN (neural)": "#e63946",
    "tree_plain (56 feats)": "#4cc9f0",
    "tree_aug  (56+repr)": "#4361ee",
    "Hybrid (blend)": "#2d6a4f",
}
DEFAULT_COLOUR = "#888888"


# ── Helpers ────────────────────────────────────────────────────────────────────


def load_run(run_dir: Path) -> dict:
    """Load all artefacts from a checkpoint folder into a single dict."""
    data: dict = {"run_dir": run_dir, "run_name": run_dir.name}

    # losses
    losses_path = run_dir / "losses.json"
    if losses_path.exists():
        with open(losses_path) as f:
            data["losses"] = json.load(f)
    else:
        data["losses"] = None

    # baselines + model metrics (baselines.json from train.py, eval_results.json from train_aug.py)
    bl_path = run_dir / "baselines.json"
    eval_path = run_dir / "eval_results.json"
    if bl_path.exists():
        with open(bl_path) as f:
            data["results"] = json.load(f)
    elif eval_path.exists():
        with open(eval_path) as f:
            data["results"] = json.load(f)
    else:
        data["results"] = None

    # config
    cfg_path = run_dir / "config.json"
    if cfg_path.exists():
        with open(cfg_path) as f:
            data["config"] = json.load(f)
    else:
        data["config"] = None

    return data


# ── Plot 1: Loss curve ─────────────────────────────────────────────────────────


def plot_loss_curve(data: dict, ax: plt.Axes) -> None:
    losses = data["losses"]
    if losses is None:
        ax.text(
            0.5,
            0.5,
            "losses.json not found",
            ha="center",
            va="center",
            transform=ax.transAxes,
            color="grey",
        )
        return

    train = losses["train"]
    val = losses["val"]
    epochs = range(1, len(train) + 1)

    ax.plot(epochs, train, marker="o", ms=4, lw=2, color="#e63946", label="Train")
    ax.plot(epochs, val, marker="s", ms=4, lw=2, color="#4cc9f0", label="Val")

    # Mark best val epoch
    best_epoch = int(np.argmin(val)) + 1
    best_val = min(val)
    ax.axvline(
        best_epoch,
        color="#f77f00",
        lw=1.2,
        ls="--",
        alpha=0.8,
        label=f"Best val (ep {best_epoch})",
    )
    ax.scatter([best_epoch], [best_val], color="#f77f00", zorder=5, s=60)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Weighted Huber Loss")
    ax.set_title(f"Training curve — {data['run_name']}")
    ax.legend(fontsize=9)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.grid(alpha=0.3)

    # Annotate with final train/val values
    ax.annotate(
        f"train: {train[-1]:.4f}\nval:   {val[-1]:.4f}\nbest val: {best_val:.4f}",
        xy=(0.98, 0.95),
        xycoords="axes fraction",
        ha="right",
        va="top",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8),
    )


# ── Plot 2 & 3: Per-horizon bar charts ────────────────────────────────────────


def _bar_chart(ax: plt.Axes, results: dict, metric: str, title: str) -> None:
    """Generic grouped bar chart for mae_per_horizon or rmse_per_horizon."""
    models = list(results.keys())
    n_models = len(models)
    n_horizons = len(HORIZON_NAMES)

    x = np.arange(n_horizons)
    bar_w = 0.8 / n_models

    for i, model in enumerate(models):
        vals = results[model][metric]
        colour = MODEL_COLOURS.get(model, DEFAULT_COLOUR)
        offset = (i - n_models / 2 + 0.5) * bar_w
        bars = ax.bar(
            x + offset,
            vals,
            bar_w,
            label=model,
            color=colour,
            alpha=0.88,
            edgecolor="white",
            lw=0.4,
        )

        # Value label on top of each bar
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=5.5,
                rotation=90,
                color=colour,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(HORIZON_NAMES)
    ax.set_ylabel(metric.replace("_per_horizon", "").upper())
    ax.set_title(title)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.22)  # headroom for labels


def plot_mae_bars(data: dict, ax: plt.Axes) -> None:
    if data["results"] is None:
        ax.text(
            0.5,
            0.5,
            "No results file found",
            ha="center",
            va="center",
            transform=ax.transAxes,
            color="grey",
        )
        return
    _bar_chart(
        ax, data["results"], "mae_per_horizon", f"Per-horizon MAE — {data['run_name']}"
    )


def plot_rmse_bars(data: dict, ax: plt.Axes) -> None:
    if data["results"] is None:
        ax.text(
            0.5,
            0.5,
            "No results file found",
            ha="center",
            va="center",
            transform=ax.transAxes,
            color="grey",
        )
        return
    _bar_chart(
        ax,
        data["results"],
        "rmse_per_horizon",
        f"Per-horizon RMSE — {data['run_name']}",
    )


# ── Plot 4: Total MAE ranking ─────────────────────────────────────────────────


def plot_total_mae(data: dict, ax: plt.Axes) -> None:
    if data["results"] is None:
        return

    results = data["results"]
    models = sorted(results, key=lambda m: results[m]["mae_total"])
    totals = [results[m]["mae_total"] for m in models]
    colours = [MODEL_COLOURS.get(m, DEFAULT_COLOUR) for m in models]

    bars = ax.barh(models, totals, color=colours, alpha=0.88, edgecolor="white", lw=0.5)
    for bar, v in zip(bars, totals):
        ax.text(
            v + 0.003,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.4f}",
            va="center",
            fontsize=8,
        )

    ax.set_xlabel("Total MAE (avg across 6 horizons)")
    ax.set_title("Model ranking")
    ax.set_xlim(0, max(totals) * 1.18)
    ax.grid(axis="x", alpha=0.3)
    ax.invert_yaxis()  # best (lowest) at top


# ── Console summary ────────────────────────────────────────────────────────────


def print_summary(data: dict) -> None:
    sep = "═" * 80
    thin = "─" * 80

    print(f"\n{sep}")
    print(f"  Run: {data['run_name']}   ({data['run_dir']})")
    print(sep)

    # Config
    cfg = data.get("config")
    if cfg:
        mcfg = cfg.get("model", {})
        tcfg = cfg.get("training", {})
        print(f"\n{'MODEL CONFIG':─<40}")
        # Detect architecture from config keys
        if "hidden_channels" in mcfg:
            # TCNN_lite config
            print(
                f"  seq_len={mcfg.get('seq_len')}   hidden_channels={mcfg.get('hidden_channels')}"
                f"  num_tcn_blocks={mcfg.get('num_tcn_blocks')}  kernel={mcfg.get('kernel_size')}"
            )
            print(
                f"  fourier_len={mcfg.get('fourier_len')}  top_k={mcfg.get('top_k_fourier')}"
                f"  fnn_hidden={mcfg.get('fnn_hidden')}  dropout={mcfg.get('dropout')}"
            )
        else:
            # LightTCN / Hybrid config
            print(
                f"  seq_len={mcfg.get('seq_len')}   hidden={mcfg.get('hidden')}"
                f"  num_blocks={mcfg.get('num_blocks')}  kernel={mcfg.get('kernel_size', 3)}"
            )
            print(
                f"  repr_dim={mcfg.get('repr_dim')}"
                f"  fnn_hidden={mcfg.get('fnn_hidden')}  dropout={mcfg.get('dropout')}"
            )
        print(f"\n{'TRAINING CONFIG':─<40}")
        print(
            f"  epochs={tcfg.get('epochs')}  batch={tcfg.get('batch_size')}"
            f"  lr={tcfg.get('lr')}  wd={tcfg.get('weight_decay')}"
            f"  patience={tcfg.get('patience')}  amp={tcfg.get('amp')}"
        )
        print(
            f"  num_samples={tcfg.get('num_samples', tcfg.get('max_rows'))}  device={tcfg.get('device')}"
        )

    # Loss curve summary
    losses = data.get("losses")
    if losses:
        train, val = losses["train"], losses["val"]
        best_ep = int(np.argmin(val)) + 1
        best_val = min(val)
        stopped = len(train)
        print(f"\n{'TRAINING LOSSES':─<40}")
        print(f"  Epochs completed : {stopped}")
        print(f"  Best val epoch   : {best_ep}  (loss={best_val:.5f})")
        print(f"  Final train loss : {train[-1]:.5f}")
        print(f"  Final val loss   : {val[-1]:.5f}")
        gap = val[-1] - train[-1]
        print(
            f"  Generalisation gap (val-train) : {gap:+.5f}"
            + ("  ← mild overfit" if gap > 0.1 else "")
        )

    # Metrics table
    results = data.get("results")
    if results:
        col_w = 10
        header = f"{'Model':<18s}  {'Avg MAE':>{col_w}s}  " + "  ".join(
            f"{n:>{col_w}s}" for n in HORIZON_NAMES
        )
        print(f"\n{'TEST METRICS (normalised-scale MAE)':─<80}")
        print(header)
        print(thin)

        ranked = sorted(results, key=lambda m: results[m]["mae_total"])
        # Find the primary model for comparison tags
        _primary = None
        for _cand in ["Hybrid (blend)", "TCNN_lite", "LightTCN (neural)"]:
            if _cand in results:
                _primary = _cand
                break
        _primary_total = results[_primary]["mae_total"] if _primary else None

        for model in ranked:
            m = results[model]
            total = m["mae_total"]
            per_h = m["mae_per_horizon"]
            tag = ""
            if model != _primary and _primary_total is not None:
                diff = total - _primary_total
                tag = f"  ({'+' if diff >= 0 else ''}{diff:.4f} vs {_primary})"
            row = f"{model:<18s}  {total:>{col_w}.4f}  " + "  ".join(
                f"{v:>{col_w}.4f}" for v in per_h
            )
            print(row + tag)

        print(thin)
        print(f"\n{'TEST METRICS (normalised-scale RMSE)':─<80}")
        print(header)
        print(thin)
        for model in ranked:
            m = results[model]
            per_h = m["rmse_per_horizon"]
            print(
                f"{model:<18s}  {'':>{col_w}s}  "
                + "  ".join(f"{v:>{col_w}.4f}" for v in per_h)
            )
        print(thin)

    print(f"\n{sep}\n")


# ── Baseline computation ───────────────────────────────────────────────────────


def compute_baselines(data: dict) -> dict:
    """
    Reconstruct the train/test split from config.json and fit the same
    sklearn baselines that train.py uses:
        Persistence, Ridge, ElasticNet, KNeighbors,
        RandomForest, ExtraTrees, HistGBM, GBM

    Returns a dict {model_name: {mae_per_horizon, rmse_per_horizon, mae_total}}
    to be merged into data["results"].
    """
    cfg = data.get("config")
    if cfg is None:
        print("[baselines] config.json not found – cannot reconstruct splits")
        return {}

    tcfg = cfg.get("training", {})
    mcfg = cfg.get("model", {})
    seq_len = int(mcfg.get("seq_len", 1440))
    num_samples = int(tcfg.get("num_samples", 100_000))
    split_seed = int(tcfg.get("split_seed", 42))
    train_frac = 0.70
    val_frac = 0.15

    import pandas as pd
    from sklearn.preprocessing import StandardScaler
    from utils.dataset import HouseholdDataset, make_baseline_features_indexed

    print(f"\n[baselines] Loading {DATA_PATH} …")
    df = pd.read_csv(DATA_PATH)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df.sort_values("Timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)

    ds = HouseholdDataset(df, scaler=StandardScaler(), seq_len=seq_len, fit_scaler=True)
    n_valid = len(ds)

    rng = np.random.default_rng(split_seed)
    pool = np.arange(n_valid)
    if 0 < num_samples < n_valid:
        pool = rng.choice(pool, size=num_samples, replace=False)
        pool.sort()

    perm = rng.permutation(len(pool))
    n_train = int(len(pool) * train_frac)
    n_val = int(len(pool) * val_frac)
    train_idx = pool[perm[:n_train]]
    test_idx = pool[perm[n_train + n_val :]]

    print(
        f"[baselines] Splits: train={len(train_idx):,}  test={len(test_idx):,}  "
        f"(seed={split_seed})"
    )

    X_train, y_train = make_baseline_features_indexed(ds, train_idx)
    X_test, y_test = make_baseline_features_indexed(ds, test_idx)
    print(f"[baselines] Feature matrix: X_train={X_train.shape}  X_test={X_test.shape}")

    results: dict = {}

    def _metrics(name: str, y_pred: np.ndarray) -> None:
        mae_h = np.abs(y_test - y_pred).mean(axis=0).tolist()
        rmse_h = np.sqrt(((y_test - y_pred) ** 2).mean(axis=0)).tolist()
        results[name] = {
            "mae_per_horizon": mae_h,
            "rmse_per_horizon": rmse_h,
            "mae_total": float(np.mean(mae_h)),
        }
        print(
            f"  {name:<22s}  avg={results[name]['mae_total']:.4f}  "
            + "  ".join(f"{n}={v:.4f}" for n, v in zip(HORIZON_NAMES, mae_h))
        )

    # ── Persistence – repeat current normalised power for all horizons ────────
    rows = np.asarray(test_idx, dtype=np.intp) + ds.start
    current = ds.power_seq[rows].reshape(-1, 1).repeat(6, axis=1)
    _metrics("Persistence", current)

    from sklearn.ensemble import (
        ExtraTreesRegressor,
        HistGradientBoostingRegressor,
        RandomForestRegressor,
    )
    from sklearn.linear_model import ElasticNet, Ridge
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.neighbors import KNeighborsRegressor

    print("[baselines] Fitting Ridge …")
    _metrics(
        "Ridge",
        MultiOutputRegressor(Ridge(alpha=1.0), n_jobs=-1)
        .fit(X_train, y_train)
        .predict(X_test),
    )

    print("[baselines] Fitting ElasticNet …")
    _metrics(
        "ElasticNet",
        MultiOutputRegressor(
            ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=2000), n_jobs=-1
        )
        .fit(X_train, y_train)
        .predict(X_test),
    )

    print("[baselines] Fitting KNeighbors (k=10) …")
    _metrics(
        "KNeighbors",
        KNeighborsRegressor(n_neighbors=10, n_jobs=-1)
        .fit(X_train, y_train)
        .predict(X_test),
    )

    print("[baselines] Fitting RandomForest …")
    _metrics(
        "RandomForest",
        RandomForestRegressor(
            n_estimators=100, max_depth=10, n_jobs=-1, random_state=42
        )
        .fit(X_train, y_train)
        .predict(X_test),
    )

    print("[baselines] Fitting ExtraTrees …")
    _metrics(
        "ExtraTrees",
        ExtraTreesRegressor(n_estimators=100, max_depth=10, n_jobs=-1, random_state=42)
        .fit(X_train, y_train)
        .predict(X_test),
    )

    print("[baselines] Fitting HistGBM (6×) …")
    hgb_preds = np.zeros_like(y_test)
    for h in range(6):
        hgb_preds[:, h] = (
            HistGradientBoostingRegressor(
                max_iter=300,
                max_depth=6,
                learning_rate=0.05,
                l2_regularization=0.1,
                random_state=42,
            )
            .fit(X_train, y_train[:, h])
            .predict(X_test)
        )
    _metrics("HistGBM", hgb_preds)

    return results


# ── Main ───────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Plot and print results for a TCNN_lite or HybridForecaster run."
    )
    p.add_argument(
        "run_name",
        nargs="?",
        default=None,
        help="Folder name under model_wieghts/ (e.g. run_20260303_184855). "
        "Defaults to the most-recent run.",
    )
    p.add_argument(
        "--save",
        type=str,
        default=None,
        metavar="PATH",
        help="Save the figure to this path instead of showing interactively.",
    )
    p.add_argument(
        "--baselines",
        action="store_true",
        default=False,
        help="Fit sklearn baselines (Persistence, Ridge, ElasticNet, KNeighbors, "
        "RandomForest, ExtraTrees, HistGBM) from the reconstructed train/test "
        "split and include them in the plots and summary table. Skipped "
        "automatically if baselines are already present in the saved results file. "
        "Note: slow GBM is omitted here for speed; train_aug.py includes it.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Resolve run directory
    if args.run_name is None:
        # Pick the most recently modified folder in CKPT_ROOT
        candidates = [d for d in CKPT_ROOT.iterdir() if d.is_dir()]
        if not candidates:
            sys.exit(f"[error] No runs found in {CKPT_ROOT}")
        run_dir = max(candidates, key=lambda d: d.stat().st_mtime)
        print(f"[info] No run name given – using latest: {run_dir.name}")
    else:
        run_dir = CKPT_ROOT / args.run_name
        if not run_dir.exists():
            sys.exit(f"[error] Run directory not found: {run_dir}")

    data = load_run(run_dir)

    # ── Optionally compute and merge baselines ────────────────────────────────
    if args.baselines:
        # Check whether baselines are already embedded in the results file
        _baseline_names = {"Persistence", "Ridge", "HistGBM", "GBM", "ExtraTrees"}
        existing = set(data.get("results") or {})
        if _baseline_names & existing:
            print(
                "[baselines] Baselines already present in results file – skipping recompute."
            )
        else:
            bl = compute_baselines(data)
            if bl:
                if data["results"] is None:
                    data["results"] = bl
                else:
                    data["results"] = {**data["results"], **bl}

    print_summary(data)

    # ── Figure ────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(18, 12))
    # Detect model type from config or run name
    _model_label = (
        "HybridForecaster" if data["run_name"].startswith("hybrid") else "TCNN_lite"
    )
    fig.suptitle(f"{_model_label} results  ·  {data['run_name']}", fontsize=14, y=0.98)

    gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.35)

    ax_loss = fig.add_subplot(gs[0, 0])
    ax_rank = fig.add_subplot(gs[0, 1:])
    ax_mae_bars = fig.add_subplot(gs[1, :2])
    ax_rmse_bars = fig.add_subplot(gs[1, 2])

    plot_loss_curve(data, ax_loss)
    plot_total_mae(data, ax_rank)
    plot_mae_bars(data, ax_mae_bars)
    plot_rmse_bars(data, ax_rmse_bars)

    if args.save:
        save_path = Path(args.save)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[saved] {save_path}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
