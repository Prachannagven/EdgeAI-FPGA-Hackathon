"""
run_hybrid.py
-------------
Load a saved HybridForecaster and run it on random samples spread across the
full dataset.  For each sample the script shows:

    Left  : normalised power history (last min(seq_len, 200) steps) with
            the 6 actual future values overlaid as markers.
    Right : per-horizon MAE bar chart comparing Hybrid prediction to the
            four sub-models (neural, tree_plain, tree_aug, hybrid blend).

A compact summary table and per-horizon aggregate MAE are printed to stdout.

Usage
-----
    python src/run_hybrid.py
    python src/run_hybrid.py hybrid_20260303_214721
    python src/run_hybrid.py hybrid_20260303_214721 --n 12 --seed 7
    python src/run_hybrid.py hybrid_20260303_214721 --save samples.png

Arguments
---------
    run_name    Folder name under model_wieghts/ that contains hybrid.pkl.
                Defaults to the most-recently modified hybrid_* folder.
    --n         Number of random samples to visualise (default: 6).
    --seed      RNG seed for sample selection (default: 0).
    --device    Torch device for neural forward pass (default: cuda if available).
    --save      Save figure to this path instead of showing interactively.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as mgridspec
import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

DATA_PATH = ROOT_DIR / "data" / "household_clean.csv"
CKPT_ROOT = ROOT_DIR / "model_wieghts"

HORIZON_NAMES = ["5-min", "30-min", "1-hour", "6-hour", "12-hour", "1-day"]
HORIZONS = [5, 30, 60, 360, 720, 1440]

# Colours
C_ACTUAL = "#e63946"
C_HYBRID = "#2d6a4f"
C_NEURAL = "#f77f00"
C_PLAIN = "#4cc9f0"
C_AUG = "#4361ee"
C_HISTORY = "#adb5bd"
C_HGBM_BASE = "#9b2226"  # dark red  – standalone HistGBM baseline
C_LGBM_BASE = "#606c38"  # olive     – standalone LightGBM / XGBoost baseline


# ── CLI ───────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run HybridForecaster on random samples")
    p.add_argument(
        "run_name",
        nargs="?",
        default=None,
        help="Folder name under model_wieghts/ (must contain hybrid.pkl). "
        "Defaults to the most-recently modified hybrid_* folder.",
    )
    p.add_argument(
        "--n",
        type=int,
        default=6,
        metavar="N",
        help="Number of random samples to pick (default: 6).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="RNG seed for sample selection (default: 0).",
    )
    p.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device ('cuda', 'cpu'). Defaults to cuda if available.",
    )
    p.add_argument(
        "--save",
        type=str,
        default=None,
        metavar="PATH",
        help="Save figure to this path instead of displaying.",
    )
    p.add_argument(
        "--no_baselines",
        action="store_true",
        default=False,
        help="Skip fitting standalone HistGBM / LightGBM baseline models.",
    )
    p.add_argument(
        "--val_split",
        action="store_true",
        default=False,
        help="Evaluate on the held-out validation split "
        "(seed=42, 100k pool, 70/15/15) instead of random samples.",
    )
    p.add_argument(
        "--plot_n",
        type=int,
        default=6,
        metavar="N",
        help="Max per-sample panels to draw in the detail figure (default: 6). "
        "When total samples > 20, an aggregate figure is always shown.",
    )
    return p.parse_args()


# ── Helpers ───────────────────────────────────────────────────────────────────


def resolve_run_dir(run_name: str | None) -> Path:
    if run_name is not None:
        d = CKPT_ROOT / run_name
        if not d.exists():
            sys.exit(f"[error] Run directory not found: {d}")
        return d
    # auto-select: most recently modified hybrid_* folder that has hybrid.pkl
    candidates = [
        d
        for d in CKPT_ROOT.iterdir()
        if d.is_dir() and d.name.startswith("hybrid") and (d / "hybrid.pkl").exists()
    ]
    if not candidates:
        sys.exit(f"[error] No hybrid_* run with hybrid.pkl found in {CKPT_ROOT}")
    chosen = max(candidates, key=lambda d: d.stat().st_mtime)
    print(f"[info] Auto-selected run: {chosen.name}")
    return chosen


def denorm(arr: np.ndarray, mean: float, std: float) -> np.ndarray:
    """Inverse-normalise from standardised space back to original kW."""
    return arr * std + mean


# ── Inference for one batch of indices ───────────────────────────────────────


@torch.inference_mode()
def predict_all_components(
    hf,
    ds,
    feat_builder,
    indices: np.ndarray,
    device: torch.device,
    batch_size: int = 2048,
) -> dict[str, np.ndarray]:
    """
    Returns dict of (N, 6) arrays in normalised scale:
        neural, tree_plain, tree_aug, hybrid
    Batches the neural pass so arbitrarily large index sets work.
    """
    from torch.utils.data import DataLoader, Subset

    hf.neural.eval().to(device)

    loader = DataLoader(
        Subset(ds, indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    all_pred_n, all_repr, all_y, all_x = [], [], [], []
    for x_b, tf_b, ps_b, y_b in loader:
        pn, r = hf.neural(
            x_b.to(device, non_blocking=True),
            tf_b.to(device, non_blocking=True),
            ps_b.to(device, non_blocking=True),
        )
        all_pred_n.append(pn.cpu().numpy())
        all_repr.append(r.cpu().numpy())
        all_y.append(y_b.numpy())
        all_x.append(x_b.numpy())

    pred_n = np.concatenate(all_pred_n, axis=0)  # (N, 6)
    repr_ = np.concatenate(all_repr, axis=0)  # (N, repr_dim)
    y_true = np.concatenate(all_y, axis=0)  # (N, 6)
    x_raw = np.concatenate(all_x, axis=0)  # (N, seq_len, 1)

    X_aug = feat_builder.build(indices)  # (N, 56)
    X_taug = np.concatenate([X_aug, repr_], axis=1)  # (N, 120)

    pred_p = np.stack([hf.tree_plain[h].predict(X_aug) for h in range(6)], axis=1)
    pred_a = np.stack([hf.tree_aug[h].predict(X_taug) for h in range(6)], axis=1)

    pred_blend = np.zeros((len(indices), 6), dtype=np.float32)
    for h in range(6):
        w = hf.blend_w[h]
        pred_blend[:, h] = (
            w[0] * pred_n[:, h] + w[1] * pred_p[:, h] + w[2] * pred_a[:, h]
        )

    return {
        "actual": y_true,
        "neural": pred_n,
        "tree_plain": pred_p,
        "tree_aug": pred_a,
        "hybrid": pred_blend,
        "x_raw": x_raw,  # (N, seq_len, 1) — kept for per-sample panels
    }


# ── Aggregate comparison figure ──────────────────────────────────────────────


def _model_order(preds: dict) -> list[tuple[str, str]]:
    """Return (label, key) pairs in a fixed display order."""
    base = [
        ("Neural", "neural"),
        ("tree_plain", "tree_plain"),
        ("tree_aug", "tree_aug"),
        ("Hybrid", "hybrid"),
    ]
    for k, lbl in [
        ("hgbm_baseline", "HGBM-solo"),
        ("lgbm_baseline", "LightGBM"),
        ("xgb_baseline", "XGBoost"),
    ]:
        if k in preds:
            base.append((lbl, k))
    return base


def plot_aggregate(
    preds: dict[str, np.ndarray],
    p_mean: float,
    p_std: float,
    run_name: str,
    n_samples: int,
) -> plt.Figure:
    """
    Two-panel aggregate comparison figure:
        Top  : per-horizon MAE (kW) grouped bar chart for every model
        Bottom: absolute-error violin plots per horizon — one subplot per horizon
    """
    model_order = _model_order(preds)
    n_models = len(model_order)
    actual_kw = denorm(preds["actual"], p_mean, p_std)  # (N, 6)

    palette = [
        C_NEURAL,
        C_PLAIN,
        C_AUG,
        C_HYBRID,
        C_HGBM_BASE,
        C_LGBM_BASE,
        "#8ecae6",
        "#219ebc",
    ]

    # ── per-horizon MAE ───────────────────────────────────────────────────────
    mae_table = {}  # key → (6,) float
    for lbl, key in model_order:
        mae_table[key] = np.abs(actual_kw - denorm(preds[key], p_mean, p_std)).mean(
            axis=0
        )

    fig = plt.figure(figsize=(20, 12), constrained_layout=True)
    fig.suptitle(
        f"Aggregate comparison  ·  {run_name}  ·  {n_samples:,} samples",
        fontsize=13,
    )
    gs = mgridspec.GridSpec(2, 6, figure=fig, hspace=0.45, wspace=0.35)

    # ── Top row: single wide MAE bar chart ────────────────────────────────────
    ax_mae = fig.add_subplot(gs[0, :])
    x_pos = np.arange(6)
    bw = min(0.13, 0.85 / n_models)
    offsets = np.linspace(-(n_models - 1) / 2, (n_models - 1) / 2, n_models) * bw
    for (lbl, key), off, colour in zip(model_order, offsets, palette):
        ax_mae.bar(
            x_pos + off,
            mae_table[key],
            bw,
            color=colour,
            label=lbl,
            edgecolor="white",
            lw=0.4,
        )
    ax_mae.set_xticks(x_pos)
    ax_mae.set_xticklabels(HORIZON_NAMES)
    ax_mae.set_ylabel("MAE (kW)")
    ax_mae.set_title("Per-horizon MAE  (lower = better)", fontsize=10)
    ax_mae.legend(fontsize=8, ncol=n_models, loc="upper left")
    ax_mae.grid(axis="y", alpha=0.25)

    # ── Bottom row: per-horizon violin / strip plots ───────────────────────────
    for h, hname in enumerate(HORIZON_NAMES):
        ax = fig.add_subplot(gs[1, h])
        err_data, labels, colours = [], [], []
        for (lbl, key), colour in zip(model_order, palette):
            errs = np.abs(actual_kw[:, h] - denorm(preds[key][:, h], p_mean, p_std))
            err_data.append(errs)
            labels.append(lbl)
            colours.append(colour)

        parts = ax.violinplot(
            err_data,
            positions=range(n_models),
            showmedians=True,
            showextrema=False,
        )
        for body, colour in zip(parts["bodies"], colours):
            body.set_facecolor(colour)
            body.set_alpha(0.75)
        parts["cmedians"].set_color("black")
        parts["cmedians"].set_linewidth(1.5)

        ax.set_xticks(range(n_models))
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
        ax.set_title(hname, fontsize=9)
        ax.set_ylabel("AE (kW)" if h == 0 else "")
        ax.grid(axis="y", alpha=0.2)

    return fig


# ── Standalone GBM baselines ──────────────────────────────────────────────────


def fit_and_predict_baselines(
    feat_builder,
    ds,
    chosen_indices: np.ndarray,
    num_samples: int = 100_000,
    train_frac: float = 0.70,
    seed: int = 42,
) -> tuple[dict[str, np.ndarray], str | None]:
    """
    Reproduce the training-time data split (same seed / fractions as
    train_aug.py), fit two fully independent GBM baselines on the 56
    aug features only, and predict on `chosen_indices`.

    Baseline 1 – HistGradientBoostingRegressor  (sklearn, always available)
    Baseline 2 – LightGBM  (preferred fast GBDT; falls back to XGBoost
                             if lgbm is not installed)

    Returns
    -------
    baseline_preds : dict  {key -> (N, 6) float32}
    lgbm_key       : str | None  key used for the second baseline
    """
    from sklearn.ensemble import HistGradientBoostingRegressor as HGBR

    # ── Replicate the training split from train_aug.py ────────────────────────
    n = len(ds)
    pool_size = min(num_samples, n)
    rng_split = np.random.default_rng(seed)
    pool = rng_split.choice(n, size=pool_size, replace=False)
    pool = np.sort(pool)
    n_train = int(len(pool) * train_frac)
    train_idx = pool[:n_train]

    hgb_kw = dict(
        max_iter=300,
        max_depth=6,
        learning_rate=0.05,
        l2_regularization=0.1,
        random_state=42,
    )

    print(f"\n[baselines] Building aug features  (train_n={n_train:,}) …")
    X_train = feat_builder.build(train_idx)  # (N_train, 56)
    y_train = feat_builder.build_y(train_idx)  # (N_train, 6)
    X_pred = feat_builder.build(chosen_indices)  # (N_chosen, 56)

    result: dict[str, np.ndarray] = {}

    # ── Baseline 1: standalone HistGBM ────────────────────────────────────────
    print("[baselines] Fitting standalone HistGBM …")
    hgbm_models = []
    for h_idx, hname in enumerate(HORIZON_NAMES):
        print(f"  [HistGBM] {hname} …")
        m = HGBR(**hgb_kw)
        m.fit(X_train, y_train[:, h_idx])
        hgbm_models.append(m)
    result["hgbm_baseline"] = np.stack(
        [m.predict(X_pred) for m in hgbm_models], axis=1
    ).astype(np.float32)

    # ── Baseline 2: LightGBM (fallback: XGBoost) ──────────────────────────────
    lgbm_key: str | None = None
    try:
        import lightgbm as lgb

        print("[baselines] Fitting standalone LightGBM …")
        lgbm_models = []
        for h_idx, hname in enumerate(HORIZON_NAMES):
            print(f"  [LightGBM] {hname} …")
            m = lgb.LGBMRegressor(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                reg_lambda=0.1,
                random_state=42,
                verbose=-1,
            )
            m.fit(X_train, y_train[:, h_idx])
            lgbm_models.append(m)
        result["lgbm_baseline"] = np.stack(
            [m.predict(X_pred) for m in lgbm_models], axis=1
        ).astype(np.float32)
        lgbm_key = "lgbm_baseline"
    except ImportError:
        try:
            import xgboost as xgb

            print("[baselines] LightGBM not found – fitting standalone XGBoost …")
            xgb_models = []
            for h_idx, hname in enumerate(HORIZON_NAMES):
                print(f"  [XGBoost] {hname} …")
                m = xgb.XGBRegressor(
                    n_estimators=300,
                    max_depth=6,
                    learning_rate=0.05,
                    reg_lambda=0.1,
                    random_state=42,
                    verbosity=0,
                )
                m.fit(X_train, y_train[:, h_idx])
                xgb_models.append(m)
            result["xgb_baseline"] = np.stack(
                [m.predict(X_pred) for m in xgb_models], axis=1
            ).astype(np.float32)
            lgbm_key = "xgb_baseline"
        except ImportError:
            print(
                "[baselines] Neither LightGBM nor XGBoost found; "
                "skipping second standalone baseline."
            )

    print("[baselines] Done.")
    return result, lgbm_key


# ── Plotting ──────────────────────────────────────────────────────────────────


def plot_sample(
    ax_hist: plt.Axes,
    ax_bar: plt.Axes,
    sample_idx: int,
    preds: dict[str, np.ndarray],
    ds,
    ds_index: int,
    p_mean: float,
    p_std: float,
    display_history: int = 200,
) -> None:
    """Draw one sample's history panel and per-horizon bar panel."""

    x_norm = preds["x_raw"][sample_idx, :, 0]  # (seq_len,)
    actual_norm = preds["actual"][sample_idx]  # (6,)
    hybrid_norm = preds["hybrid"][sample_idx]  # (6,)
    neural_norm = preds["neural"][sample_idx]
    plain_norm = preds["tree_plain"][sample_idx]
    aug_norm = preds["tree_aug"][sample_idx]

    # Convert to original kW scale for interpretable display
    x_kw = denorm(x_norm, p_mean, p_std)
    actual_kw = denorm(actual_norm, p_mean, p_std)
    hybrid_kw = denorm(hybrid_norm, p_mean, p_std)
    neural_kw = denorm(neural_norm, p_mean, p_std)
    plain_kw = denorm(plain_norm, p_mean, p_std)
    aug_kw = denorm(aug_norm, p_mean, p_std)

    # ── Left: history + actuals ───────────────────────────────────────────────
    seq_len = len(x_kw)
    show = min(display_history, seq_len)
    t_hist = np.arange(-show + 1, 1)  # −(show−1) … 0  (minutes)

    ax_hist.plot(t_hist, x_kw[-show:], color=C_HISTORY, lw=1.2, label="History")
    ax_hist.axvline(0, color="black", lw=0.8, ls="--", alpha=0.5)

    # Horizon ticks (positive side)
    h_minutes = [h for h in HORIZONS]
    ax_hist.scatter(
        h_minutes, actual_kw, color=C_ACTUAL, s=55, zorder=5, label="Actual", marker="o"
    )
    ax_hist.scatter(
        h_minutes,
        hybrid_kw,
        color=C_HYBRID,
        s=45,
        zorder=5,
        label="Hybrid pred",
        marker="D",
    )

    # Absolute row index → timestamp string for the title
    abs_row = ds_index + ds.start
    ts_str = ""
    if hasattr(ds, "time_feats"):
        try:
            import pandas as pd

            # Reconstruct timestamp from cyclic features is lossy; use row index
            ts_str = f"  (row {abs_row:,})"
        except Exception:
            pass

    ax_hist.set_xlabel("Minutes from now")
    ax_hist.set_ylabel("Power (kW)")
    ax_hist.set_title(f"Sample {sample_idx + 1}{ts_str}", fontsize=9)
    ax_hist.legend(fontsize=7, loc="upper left")
    ax_hist.grid(alpha=0.25)

    # ── Right: per-horizon comparison bar chart ───────────────────────────────
    x_pos = np.arange(6)

    bars_data = [
        ("Actual", actual_kw, C_ACTUAL, 0.9),
        ("Neural", neural_kw, C_NEURAL, 0.8),
        ("tree_plain", plain_kw, C_PLAIN, 0.8),
        ("tree_aug", aug_kw, C_AUG, 0.8),
        ("Hybrid", hybrid_kw, C_HYBRID, 0.9),
    ]
    # Append standalone baselines when they are present in preds
    if "hgbm_baseline" in preds:
        bars_data.append(
            (
                "HGBM-solo",
                denorm(preds["hgbm_baseline"][sample_idx], p_mean, p_std),
                C_HGBM_BASE,
                0.8,
            )
        )
    for _lgbm_key, _lgbm_lbl in (
        ("lgbm_baseline", "LightGBM"),
        ("xgb_baseline", "XGBoost"),
    ):
        if _lgbm_key in preds:
            bars_data.append(
                (
                    _lgbm_lbl,
                    denorm(preds[_lgbm_key][sample_idx], p_mean, p_std),
                    C_LGBM_BASE,
                    0.8,
                )
            )
            break

    n_bars = len(bars_data)
    bw = min(0.18, 0.9 / n_bars)  # shrink bar width when many bars
    offsets = np.linspace(-(n_bars - 1) / 2, (n_bars - 1) / 2, n_bars) * bw

    for (label, vals, colour, alpha), off in zip(bars_data, offsets):
        ax_bar.bar(
            x_pos + off,
            vals,
            bw,
            color=colour,
            alpha=alpha,
            label=label,
            edgecolor="white",
            lw=0.3,
        )

    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(HORIZON_NAMES, fontsize=8)
    ax_bar.set_ylabel("Power (kW)")
    ax_bar.set_title("Predicted vs Actual", fontsize=9)
    ax_bar.legend(fontsize=6, ncol=3)
    ax_bar.grid(axis="y", alpha=0.25)


# ── Console summary ───────────────────────────────────────────────────────────


def print_summary(
    preds: dict[str, np.ndarray],
    p_mean: float,
    p_std: float,
    blend_w: np.ndarray,
    run_name: str,
) -> None:
    sep = "═" * 80
    thin = "─" * 80

    actual = preds["actual"]
    col_w = 9

    print(f"\n{sep}")
    print(f"  HybridForecaster  ·  {run_name}  ·  {len(actual)} random samples")
    print(sep)

    # Blend weights table
    print(f"\n{'BLEND WEIGHTS':─<40}")
    header = f"  {'Horizon':<10s}" + "".join(
        f"  {'w_neural':>{col_w}s}  {'w_plain':>{col_w}s}  {'w_aug':>{col_w}s}"
    )
    print(
        f"  {'Horizon':<10s}  {'w_neural':>{col_w}s}  {'w_plain':>{col_w}s}  {'w_aug':>{col_w}s}"
    )
    print(thin)
    for h, name in enumerate(HORIZON_NAMES):
        w = blend_w[h]
        print(
            f"  {name:<10s}  {w[0]:>{col_w}.3f}  {w[1]:>{col_w}.3f}  {w[2]:>{col_w}.3f}"
        )

    # MAE comparison (normalised scale)
    print(f"\n{'PER-HORIZON MAE  (normalised scale)':─<80}")
    header = f"  {'Model':<14s}  {'Avg':>{col_w}s}" + "".join(
        f"  {n:>{col_w}s}" for n in HORIZON_NAMES
    )
    print(header)
    print(thin)

    # Build the ordered model list dynamically (include baselines if present)
    _norm_rows = [
        ("  Neural", "neural"),
        ("  tree_plain", "tree_plain"),
        ("  tree_aug", "tree_aug"),
        ("  Hybrid", "hybrid"),
    ]
    _baseline_labels = {
        "hgbm_baseline": "  HGBM-solo",
        "lgbm_baseline": "  LightGBM",
        "xgb_baseline": "  XGBoost",
    }
    for _bkey, _blabel in _baseline_labels.items():
        if _bkey in preds:
            _norm_rows.append((_blabel, _bkey))

    for label, key in _norm_rows:
        mae_h = np.abs(actual - preds[key]).mean(axis=0)
        avg = mae_h.mean()
        row = f"  {label:<14s}  {avg:>{col_w}.4f}" + "".join(
            f"  {v:>{col_w}.4f}" for v in mae_h
        )
        print(row)

    print(thin)

    # MAE in original kW scale
    print(f"\n{'PER-HORIZON MAE  (kW  – original scale)':─<80}")
    print(header.replace("normalised", "kW"))
    print(thin)
    for label, key in _norm_rows:
        mae_h = np.abs(
            denorm(actual, p_mean, p_std) - denorm(preds[key], p_mean, p_std)
        ).mean(axis=0)
        avg = mae_h.mean()
        print(
            f"  {label:<14s}  {avg:>{col_w}.4f}"
            + "".join(f"  {v:>{col_w}.4f}" for v in mae_h)
        )
    print(thin)
    print()


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    args = parse_args()
    run_dir = resolve_run_dir(args.run_name)

    device_str = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)
    print(f"[device] {device}")

    # ── Load HybridForecaster ─────────────────────────────────────────────────
    pkl_path = run_dir / "hybrid.pkl"
    if not pkl_path.exists():
        sys.exit(
            f"[error] hybrid.pkl not found in {run_dir}\n"
            f"        Run  python src/train_aug.py --run_name {run_dir.name}  first."
        )

    from models.tcn_aug import HybridForecaster, AugFeatureBuilder

    print(f"[load]   {pkl_path}")
    hf = HybridForecaster.load(pkl_path)
    hf.neural.eval().to(device)

    seq_len = hf.neural.seq_len
    print(f"[model]  {hf.neural}  |  seq_len={seq_len}")

    # ── Build dataset ─────────────────────────────────────────────────────────
    import pandas as pd
    from sklearn.preprocessing import StandardScaler
    from utils.dataset import HouseholdDataset

    print(f"[data]   Loading {DATA_PATH} …")
    df = pd.read_csv(DATA_PATH)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df.sort_values("Timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"[data]   {len(df):,} rows")

    ds = HouseholdDataset(df, scaler=StandardScaler(), seq_len=seq_len, fit_scaler=True)
    n_valid = len(ds)
    print(f"[data]   {n_valid:,} valid samples  (start={ds.start}, end={ds.end})")

    # ── Build AugFeatureBuilder ───────────────────────────────────────────────
    feat_builder = AugFeatureBuilder(ds, verbose=True)

    # ── Choose evaluation indices ─────────────────────────────────────────────────
    if args.val_split:
        # Replicate the exact training split to get held-out val indices.
        # Parameters mirror train_aug.py defaults: 100k pool, 70/15/15, seed=42.
        _num_samples = 100_000
        _train_frac = 0.70
        _val_frac = 0.15
        _pool_size = min(_num_samples, n_valid)
        _rng_s = np.random.default_rng(42)
        _pool = np.sort(_rng_s.choice(n_valid, size=_pool_size, replace=False))
        _n_train = int(len(_pool) * _train_frac)
        _n_val = int(len(_pool) * _val_frac)
        chosen = _pool[_n_train : _n_train + _n_val]
        print(
            f"[sample] Using held-out val split: "
            f"{len(chosen):,} indices  (train_frac={_train_frac}, val_frac={_val_frac}, seed=42)"
        )
    else:
        rng = np.random.default_rng(args.seed)
        chosen = rng.choice(n_valid, size=min(args.n, n_valid), replace=False)
        chosen = np.sort(chosen)
        print(f"[sample] {len(chosen):,} random indices  (seed={args.seed})")

    # ── Run inference ─────────────────────────────────────────────────────────
    print("[infer]  Running all components …")
    preds = predict_all_components(hf, ds, feat_builder, chosen, device)

    # Scaler stats for de-normalisation
    p_mean = float(ds.scaler.mean_[0])
    p_std = float(np.sqrt(ds.scaler.var_[0]))

    # ── Standalone GBM baselines ──────────────────────────────────────────────
    if not args.no_baselines:
        baseline_preds, _ = fit_and_predict_baselines(
            feat_builder,
            ds,
            chosen,
            num_samples=100_000,
            train_frac=0.70,
            seed=42,
        )
        preds.update(baseline_preds)
    else:
        print("[baselines] Skipped (--no_baselines).")

    # ── Console summary ───────────────────────────────────────────────────────
    print_summary(preds, p_mean, p_std, hf.blend_w, run_dir.name)

    # ── Figures ───────────────────────────────────────────────────────────────
    n_total = len(chosen)

    def _show_or_save(fig: plt.Figure, suffix: str = "") -> None:
        if args.save:
            sp = Path(args.save)
            dest = sp.with_name(sp.stem + suffix + sp.suffix) if suffix else sp
            fig.savefig(dest, dpi=130, bbox_inches="tight")
            print(f"[saved]  {dest}")
        else:
            plt.show()
        plt.close(fig)

    # Aggregate figure: always when > 20 samples
    if n_total > 20:
        print(f"[plot]   Drawing aggregate comparison figure  ({n_total:,} samples) …")
        fig_agg = plot_aggregate(preds, p_mean, p_std, run_dir.name, n_total)
        _show_or_save(fig_agg, "_aggregate")

    # Per-sample detail panels: capped at --plot_n (default 6)
    panel_indices = chosen[: args.plot_n]
    n_panels = len(panel_indices)
    panel_preds = {k: v[:n_panels] for k, v in preds.items()}

    if n_panels > 0:
        print(f"[plot]   Drawing per-sample detail panels  ({n_panels} samples) …")
        fig_det = plt.figure(figsize=(24, 5.5 * n_panels), constrained_layout=True)
        fig_det.suptitle(
            f"HybridForecaster  ·  {run_dir.name}  ·  per-sample detail",
            fontsize=13,
        )
        outer = mgridspec.GridSpec(
            n_panels, 2, figure=fig_det, hspace=0.55, wspace=0.38
        )
        for i, ds_idx in enumerate(panel_indices):
            ax_hist = fig_det.add_subplot(outer[i, 0])
            ax_bar = fig_det.add_subplot(outer[i, 1])
            plot_sample(
                ax_hist,
                ax_bar,
                sample_idx=i,
                preds=panel_preds,
                ds=ds,
                ds_index=int(ds_idx),
                p_mean=p_mean,
                p_std=p_std,
            )
        _show_or_save(fig_det, "_detail" if n_total > 20 else "")


if __name__ == "__main__":
    main()
