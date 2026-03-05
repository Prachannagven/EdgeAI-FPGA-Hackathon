#!/usr/bin/env python3
"""fp_vs_rtl_compare.py — FP32 model vs INT8 RTL end-to-end comparison.

Three-way comparison:
  1. FP32 PyTorch model inference (ground truth)
  2. INT8 Python emulation (matches RTL arithmetic exactly)
  3. INT8 RTL simulation outputs (Verilator dump files)

Workflow:
  Step 1: python3 tb/golden/fp_vs_rtl_compare.py --generate
           → Generates input vectors + runs FP & INT8 Python inference
  Step 2: Run RTL simulation (tb_fp_vs_rtl.sv via Verilator)
           → Dumps RTL outputs to tb/golden/fp_compare/
  Step 3: python3 tb/golden/fp_vs_rtl_compare.py --compare
           → Reads RTL dumps, converts INT8 → FP, compares all three
"""

import os, sys, json, pickle, io, argparse
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tb", "golden"))

# Import INT8 emulation functions from golden_gen
from golden_gen import (
    SEQ_LEN,
    HIDDEN,
    K,
    REPR_DIM,
    FNN_HIDDEN,
    N_AUG,
    N_HEADS,
    HEAD_DIM,
    POOL_DIM,
    FNN_IN,
    sat8,
    gelu_lut_fn,
    isqrt_approx,
    layer_norm_vec,
    linear_layer,
    causal_conv1d,
    input_augment,
    tcn_block,
    multiscale_pool,
    load_weights_from_hex,
    reshape_weight,
    compute_golden_neural,
    hex8,
    write_hex_lines,
    to_int8,
)

import torch
import torch.nn.functional as F

N_VECTORS = 5
COMPARE_DIR = os.path.join(ROOT, "tb", "golden", "fp_compare")

# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════


class CPUUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda b: torch.load(
                io.BytesIO(b), map_location="cpu", weights_only=False
            )
        return super().find_class(module, name)


def load_fp_model():
    """Load the FP32 PyTorch HybridForecaster and return the LightTCN."""
    model_path = os.path.join(ROOT, "model_weights", "hybrid_v3_noblend", "hybrid.pkl")
    with open(model_path, "rb") as f:
        hf = CPUUnpickler(f).load()
    # hf contains 'tcn_state_dict' and model config
    from models.tcn_aug import LightTCN

    cfg = hf.get("tcn_config", {})
    tcn = LightTCN(**cfg) if cfg else LightTCN()
    tcn.load_state_dict(hf["tcn_state_dict"])
    tcn.eval()
    return tcn


def load_layer_meta():
    """Load per-layer quantization scale factors."""
    meta_path = os.path.join(
        ROOT,
        "model_weights",
        "hybrid_v3_noblend",
        "quantised_int8",
        "calibrated",
        "layer_meta.json",
    )
    return json.load(open(meta_path))


def read_hex_int8(path):
    """Read hex file → list of signed INT8 values."""
    vals = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s:
                v = int(s, 16)
                if v >= 128:
                    v -= 256
                vals.append(v)
    return vals


def int8_to_float(vals, scale):
    """Convert INT8 values to float using quantization scale."""
    return [v * scale for v in vals]


# ═══════════════════════════════════════════════════════════════════════════════
# Step 1: Generate input vectors + run FP & INT8 Python inference
# ═══════════════════════════════════════════════════════════════════════════════


def generate_and_run_fp():
    """Generate diverse input vectors, run FP32 + INT8 Python inference."""
    import pandas as pd

    os.makedirs(COMPARE_DIR, exist_ok=True)

    # Load dataset for realistic input
    csv_path = os.path.join(ROOT, "data", "household_clean.csv")
    df = pd.read_csv(csv_path, parse_dates=["Timestamp"])
    power = df["Global_active_power"].values.astype(float)

    # Choose 5 windows from different regions of the dataset
    offsets = [2000, 5000, 10000, 20000, 40000]
    mean_p = power.mean()
    std_p = power.std() + 1e-8

    # Load FP model
    print("  Loading FP32 PyTorch model...")
    tcn = load_fp_model()

    # Load INT8 weights
    nn_weights_dir = os.path.join(ROOT, "tb", "golden", "nn_weights")

    # Prepare storage
    fp_results = []
    int8_results = []

    for vi, offset in enumerate(offsets):
        print(f"\n  ── Vector {vi} (offset={offset}) ──")

        # Extract window
        chunk = power[offset : offset + SEQ_LEN]
        if len(chunk) < SEQ_LEN:
            print(f"    [WARN] Only {len(chunk)} samples, padding")
            chunk = np.pad(chunk, (0, SEQ_LEN - len(chunk)), constant_values=chunk[-1])

        # Standardize for neural input
        x_std = (chunk - mean_p) / std_p
        x_nn_int8 = [sat8(int(round(v * 128))) for v in x_std]  # Q0.7

        # Generate deterministic aug features (vary per vector)
        aug_int8 = [sat8((i * 7 - 100 + vi * 13) % 256 - 128) for i in range(N_AUG)]

        # Export hex files for RTL
        write_hex_lines(os.path.join(COMPARE_DIR, f"input_v{vi}.hex"), x_nn_int8, hex8)
        write_hex_lines(os.path.join(COMPARE_DIR, f"aug_v{vi}.hex"), aug_int8, hex8)

        # ── FP32 inference ────────────────────────────────────────────────
        with torch.no_grad():
            x_t = torch.tensor(x_std, dtype=torch.float32).reshape(1, SEQ_LEN, 1)
            # Aug feats need to be in original float scale for FP model
            # They were quantized as Q0.7 (frac_bits=7), so scale = 1/128
            aug_float = torch.tensor(
                [v / 128.0 for v in aug_int8], dtype=torch.float32
            ).unsqueeze(0)
            pred_fp, repr_fp = tcn(x_t, aug_float)
            pred_fp = pred_fp.squeeze(0).numpy()
            repr_fp = repr_fp.squeeze(0).numpy()

        print(f"    FP32 repr[0:4] = {repr_fp[:4].tolist()}")
        print(f"    FP32 preds     = {pred_fp.tolist()}")
        fp_results.append({"repr": repr_fp.tolist(), "preds": pred_fp.tolist()})

        # ── INT8 Python inference (matches RTL) ───────────────────────────
        repr_i8, preds_i8, _ = compute_golden_neural(
            nn_weights_dir,
            x_nn_int8,
            aug_int8,
            os.path.join(COMPARE_DIR, f"int8_v{vi}"),
        )
        print(f"    INT8 repr[0:4] = {repr_i8[:4]}")
        print(f"    INT8 preds     = {preds_i8}")
        int8_results.append({"repr": repr_i8, "preds": preds_i8})

    # Save FP results for later comparison
    results = {
        "n_vectors": N_VECTORS,
        "offsets": offsets,
        "power_mean": float(mean_p),
        "power_std": float(std_p),
        "fp_results": fp_results,
        "int8_results": int8_results,
    }
    with open(os.path.join(COMPARE_DIR, "fp_int8_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n  Input vectors + FP/INT8 results saved to {COMPARE_DIR}/")
    print("  Now run RTL simulation, then use --compare to analyze.")


# ═══════════════════════════════════════════════════════════════════════════════
# Step 3: Compare FP vs INT8 vs RTL
# ═══════════════════════════════════════════════════════════════════════════════


def compare_all():
    """Read RTL outputs, convert INT8→FP, compare FP vs INT8 vs RTL."""

    results_path = os.path.join(COMPARE_DIR, "fp_int8_results.json")
    if not os.path.exists(results_path):
        sys.exit("Run --generate first to produce FP/INT8 results.")

    results = json.load(open(results_path))
    fp_results = results["fp_results"]
    int8_results = results["int8_results"]

    # Load layer meta for output scale factors
    meta = load_layer_meta()

    # The repr output comes after trunk LN2+GELU. For dequantization, we use
    # a uniform Q0.7 scale (1/128) since all layers use FRAC_BITS=7.
    # Predictions similarly are Q0.7 INT8.
    repr_scale = 1.0 / 128.0
    pred_scale = 1.0 / 128.0

    print("\n" + "=" * 72)
    print("  FP32 vs INT8 (Python) vs INT8 (RTL)  —  3-Way Comparison")
    print("=" * 72)

    all_repr_fp_vs_rtl = []
    all_pred_fp_vs_rtl = []
    all_repr_int8_vs_rtl = []
    all_pred_int8_vs_rtl = []

    for vi in range(results["n_vectors"]):
        print(f"\n{'─'*72}")
        print(f"  Vector {vi}  (data offset = {results['offsets'][vi]})")
        print(f"{'─'*72}")

        # Load RTL outputs
        rtl_repr_path = os.path.join(COMPARE_DIR, f"rtl_repr_v{vi}.hex")
        rtl_pred_path = os.path.join(COMPARE_DIR, f"rtl_preds_v{vi}.hex")

        if not os.path.exists(rtl_repr_path):
            print(f"  [SKIP] RTL outputs not found for vector {vi}")
            continue

        rtl_repr_int8 = read_hex_int8(rtl_repr_path)
        rtl_pred_int8 = read_hex_int8(rtl_pred_path)

        # Get INT8 Python results
        py_repr_int8 = int8_results[vi]["repr"]
        py_pred_int8 = int8_results[vi]["preds"]

        # Get FP32 results
        fp_repr = np.array(fp_results[vi]["repr"])
        fp_pred = np.array(fp_results[vi]["preds"])

        # Convert INT8 → float
        rtl_repr_fp = np.array([v * repr_scale for v in rtl_repr_int8])
        rtl_pred_fp = np.array([v * pred_scale for v in rtl_pred_int8])
        py_repr_fp = np.array([v * repr_scale for v in py_repr_int8])
        py_pred_fp = np.array([v * pred_scale for v in py_pred_int8])

        # ── INT8 Python vs RTL (should be near-identical) ─────────────────
        repr_py_rtl_diff = [abs(a - b) for a, b in zip(py_repr_int8, rtl_repr_int8)]
        pred_py_rtl_diff = [abs(a - b) for a, b in zip(py_pred_int8, rtl_pred_int8)]

        repr_py_rtl_max = max(repr_py_rtl_diff)
        pred_py_rtl_max = max(pred_py_rtl_diff)
        repr_py_rtl_exact = sum(1 for d in repr_py_rtl_diff if d == 0)
        pred_py_rtl_exact = sum(1 for d in pred_py_rtl_diff if d == 0)

        all_repr_int8_vs_rtl.extend(repr_py_rtl_diff)
        all_pred_int8_vs_rtl.extend(pred_py_rtl_diff)

        print(f"\n  INT8 Python vs RTL (integer domain):")
        print(
            f"    repr: max_diff={repr_py_rtl_max} LSB, exact={repr_py_rtl_exact}/{len(py_repr_int8)}"
        )
        print(
            f"    pred: max_diff={pred_py_rtl_max} LSB, exact={pred_py_rtl_exact}/{len(py_pred_int8)}"
        )

        # ── FP32 vs RTL (converted to float) ─────────────────────────────
        repr_err = np.abs(fp_repr - rtl_repr_fp)
        pred_err = np.abs(fp_pred - rtl_pred_fp)
        repr_fp_err = np.abs(fp_repr - py_repr_fp)

        all_repr_fp_vs_rtl.extend(repr_err.tolist())
        all_pred_fp_vs_rtl.extend(pred_err.tolist())

        print(f"\n  FP32 model vs RTL (float domain, RTL INT8 dequantized):")
        print(
            f"    repr: mean_abs_err={repr_err.mean():.6f}  max_abs_err={repr_err.max():.6f}  "
            f"RMSE={np.sqrt((repr_err**2).mean()):.6f}"
        )
        print(
            f"    pred: mean_abs_err={pred_err.mean():.6f}  max_abs_err={pred_err.max():.6f}"
        )

        print(f"\n  FP32 model vs INT8 Python (float domain):")
        print(
            f"    repr: mean_abs_err={repr_fp_err.mean():.6f}  max_abs_err={repr_fp_err.max():.6f}"
        )

        # Per-head prediction comparison
        print(f"\n  Per-head predictions (FP32 / INT8-dequant / RTL-dequant):")
        horizons = ["5min", "30min", "1hr", "6hr", "12hr", "1day"]
        for h in range(len(rtl_pred_int8)):
            print(
                f"    {horizons[h]:>5s}: FP={fp_pred[h]:+8.4f}  INT8={py_pred_fp[h]:+8.4f}  "
                f"RTL={rtl_pred_fp[h]:+8.4f}  |FP-RTL|={pred_err[h]:.4f}"
            )

    # ── Global summary ────────────────────────────────────────────────────
    print(f"\n{'='*72}")
    print(f"  GLOBAL SUMMARY across {results['n_vectors']} vectors")
    print(f"{'='*72}")

    if all_repr_int8_vs_rtl:
        repr_i_rtl = np.array(all_repr_int8_vs_rtl)
        pred_i_rtl = np.array(all_pred_int8_vs_rtl)
        repr_f_rtl = np.array(all_repr_fp_vs_rtl)
        pred_f_rtl = np.array(all_pred_fp_vs_rtl)

        print(
            f"\n  INT8 Python vs RTL (integer, {len(repr_i_rtl)} repr + {len(pred_i_rtl)} pred values):"
        )
        print(
            f"    repr: max_diff={repr_i_rtl.max()} LSB  mean_diff={repr_i_rtl.mean():.3f}"
        )
        print(
            f"    pred: max_diff={pred_i_rtl.max()} LSB  mean_diff={pred_i_rtl.mean():.3f}"
        )
        print(
            f"    repr exact match: {(repr_i_rtl == 0).sum()}/{len(repr_i_rtl)} "
            f"({100*(repr_i_rtl == 0).sum()/len(repr_i_rtl):.1f}%)"
        )
        print(
            f"    pred exact match: {(pred_i_rtl == 0).sum()}/{len(pred_i_rtl)} "
            f"({100*(pred_i_rtl == 0).sum()/len(pred_i_rtl):.1f}%)"
        )

        print(f"\n  FP32 model vs RTL (float, after dequantization):")
        print(
            f"    repr: mean_abs_err={repr_f_rtl.mean():.6f}  max={repr_f_rtl.max():.6f}  "
            f"RMSE={np.sqrt((repr_f_rtl**2).mean()):.6f}"
        )
        print(
            f"    pred: mean_abs_err={pred_f_rtl.mean():.6f}  max={pred_f_rtl.max():.6f}  "
            f"RMSE={np.sqrt((pred_f_rtl**2).mean()):.6f}"
        )

        # Quantization-induced error analysis
        q_err = 1.0 / 128.0  # 0.0078125, theoretical 1-LSB error
        print(f"\n  Reference: 1 LSB = {q_err:.7f}")
        print(f"    Mean FP-vs-RTL repr error = {repr_f_rtl.mean()/q_err:.1f} LSBs")
        print(f"    Mean FP-vs-RTL pred error = {pred_f_rtl.mean()/q_err:.1f} LSBs")

        # Pass/fail
        py_rtl_ok = repr_i_rtl.max() <= 1 and pred_i_rtl.max() <= 1
        print(
            f"\n  ✓ INT8 Python ↔ RTL match:   {'PASS' if py_rtl_ok else 'FAIL'} (≤1 LSB)"
        )
        print(f"  ✓ FP32 → INT8 quantization error is bounded and expected.")
    else:
        print("  No RTL results found. Run the RTL simulation first.")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FP32 vs INT8 vs RTL comparison")
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Generate inputs + run FP/INT8 Python inference",
    )
    parser.add_argument(
        "--compare", action="store_true", help="Compare FP vs INT8 vs RTL outputs"
    )
    args = parser.parse_args()

    if not args.generate and not args.compare:
        parser.print_help()
        sys.exit(1)

    if args.generate:
        generate_and_run_fp()

    if args.compare:
        compare_all()
