#!/usr/bin/env python3
"""verify_golden_vs_pytorch.py — Cross-check golden testbench vectors against PyTorch model.

Runs:
  1. PyTorch FP32 float inference (the ground truth)
  2. Python integer-only forward pass (what gen_spi_vectors.py uses)
  3. Compares the two to identify where the integer forward diverges

Also checks weights loaded from HEX match the NPZ quantized weights.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "tb" / "golden"))
sys.path.insert(0, str(ROOT / "src"))
from artifact_paths import SPI_EVAL_DIR

from gen_stream_eval_vectors import (
    asr_round,
    build_stream_inputs,
    compute_aug_features,
    int_avg_pool,
    int_conv1d,
    int_linear,
    int_relu,
    int_residual_add,
    integer_forward_from_int,
    pack_pred,
    sat,
    twos_hex,
)


def load_quantized():
    """Load quantized INT16 weights and scale metadata."""
    npz_path = ROOT / "weights" / "quantized_weights" / "tcnlite_int16.npz"
    meta_path = ROOT / "weights" / "quantized_weights" / "tcnlite_int16_meta.json"
    qnpz = np.load(npz_path)
    qweights = {k: qnpz[k] for k in qnpz.files}
    with open(meta_path) as f:
        scales = json.load(f)
    return qweights, scales


def read_hex_signed16(path: Path) -> np.ndarray:
    """Read a hex file of signed 16-bit values."""
    vals = []
    for line in path.read_text().strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        v = int(line, 16)
        if v >= 0x8000:
            v -= 0x10000
        vals.append(v)
    return np.array(vals, dtype=np.int64)


def read_hex_signed32(path: Path) -> np.ndarray:
    """Read a hex file of signed 32-bit values."""
    vals = []
    for line in path.read_text().strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        v = int(line, 16)
        if v >= 0x80000000:
            v -= 0x100000000
        vals.append(v)
    return np.array(vals, dtype=np.int64)


def verify_weight_hex(qweights: dict, spi_dir: Path):
    """Verify that the HEX weight files match the NPZ weights (with K-flip for convs)."""
    print("\n" + "=" * 60)
    print("WEIGHT HEX vs NPZ VERIFICATION")
    print("=" * 60)

    conv_keys = {
        "tcn.b0.conv1.weight",
        "tcn.b0.conv2.weight",
        "tcn.b1.conv1.weight",
        "tcn.b1.conv2.weight",
        "tcn.b2.conv1.weight",
        "tcn.b2.conv2.weight",
    }
    mapping = {
        "tcn.b0.conv1.weight": ("b0_c1_w.hex", 16),
        "tcn.b0.conv1.bias": ("b0_c1_b.hex", 32),
        "tcn.b0.conv2.weight": ("b0_c2_w.hex", 16),
        "tcn.b0.conv2.bias": ("b0_c2_b.hex", 32),
        "tcn.b0.skip.weight": ("b0_sk_w.hex", 16),
        "tcn.b0.skip.bias": ("b0_sk_b.hex", 32),
        "tcn.b1.conv1.weight": ("b1_c1_w.hex", 16),
        "tcn.b1.conv1.bias": ("b1_c1_b.hex", 32),
        "tcn.b1.conv2.weight": ("b1_c2_w.hex", 16),
        "tcn.b1.conv2.bias": ("b1_c2_b.hex", 32),
        "tcn.b2.conv1.weight": ("b2_c1_w.hex", 16),
        "tcn.b2.conv1.bias": ("b2_c1_b.hex", 32),
        "tcn.b2.conv2.weight": ("b2_c2_w.hex", 16),
        "tcn.b2.conv2.bias": ("b2_c2_b.hex", 32),
        "fnn.0.weight": ("fnn_l0_w.hex", 16),
        "fnn.0.bias": ("fnn_l0_b.hex", 32),
        "fnn.1.weight": ("fnn_l1_w.hex", 16),
        "fnn.1.bias": ("fnn_l1_b.hex", 32),
        "fnn.2.weight": ("fnn_l2_w.hex", 16),
        "fnn.2.bias": ("fnn_l2_b.hex", 32),
    }

    all_ok = True
    for key, (fname, bits) in mapping.items():
        hex_path = spi_dir / fname
        if not hex_path.exists():
            print(f"  MISSING: {fname}")
            all_ok = False
            continue

        if bits == 16:
            hex_vals = read_hex_signed16(hex_path)
        else:
            hex_vals = read_hex_signed32(hex_path)

        npz_data = qweights[key]
        # Apply same K-flip as write_weight_hex for conv weights
        if key in conv_keys:
            npz_data = np.ascontiguousarray(npz_data[:, :, ::-1])

        npz_flat = npz_data.flatten().astype(np.int64)
        if len(hex_vals) != len(npz_flat):
            print(f"  SIZE MISMATCH {key}: hex={len(hex_vals)} npz={len(npz_flat)}")
            all_ok = False
            continue

        diff = np.sum(hex_vals != npz_flat)
        if diff > 0:
            print(f"  MISMATCH {key}: {diff}/{len(npz_flat)} values differ")
            idx = np.where(hex_vals != npz_flat)[0]
            for j in idx[:5]:
                print(f"    [{j}] hex={hex_vals[j]} npz={npz_flat[j]}")
            all_ok = False
        else:
            print(f"  OK: {key} ({len(npz_flat)} values)")

    print(f"\nWeight verification: {'PASS' if all_ok else 'FAIL'}")
    return all_ok


def verbose_integer_forward(qweights, scales, x_tcn_int, x_aug_int):
    """Integer forward pass with verbose per-layer output for debugging."""
    bits = 16
    x_int = x_tcn_int[np.newaxis, np.newaxis, :].astype(np.int64)
    x_aug = x_aug_int[np.newaxis, :].astype(np.int64)
    cur_frac = scales["input_tcn"]["a_frac_bits"]
    aug_frac = scales["input_aug"]["a_frac_bits"]

    intermediates = {}

    for i in range(3):
        p = f"tcn.b{i}"
        d = 2**i

        if f"{p}.skip.weight" in qweights:
            skip_wf = scales[f"{p}.skip"]["w_frac_bits"]
            skip_af = scales[f"{p}.skip"]["a_frac_bits"]
            residual = int_conv1d(
                x_int,
                qweights[f"{p}.skip.weight"],
                qweights[f"{p}.skip.bias"],
                1,
                cur_frac,
                skip_wf,
                skip_af,
                bits,
            )
            skip_frac = skip_af
            intermediates[f"b{i}_skip"] = residual.copy()
        else:
            residual = x_int
            skip_frac = cur_frac

        c1_wf = scales[f"{p}.conv1"]["w_frac_bits"]
        c1_af = scales[f"{p}.conv1"]["a_frac_bits"]
        x_int = int_conv1d(
            x_int,
            qweights[f"{p}.conv1.weight"],
            qweights[f"{p}.conv1.bias"],
            d,
            cur_frac,
            c1_wf,
            c1_af,
            bits,
        )
        intermediates[f"b{i}_c1_pre_relu"] = x_int.copy()
        x_int = int_relu(x_int)
        intermediates[f"b{i}_c1_post_relu"] = x_int.copy()

        c2_wf = scales[f"{p}.conv2"]["w_frac_bits"]
        c2_af = scales[f"{p}.conv2"]["a_frac_bits"]
        x_int = int_conv1d(
            x_int,
            qweights[f"{p}.conv2.weight"],
            qweights[f"{p}.conv2.bias"],
            d,
            c1_af,
            c2_wf,
            c2_af,
            bits,
        )
        intermediates[f"b{i}_c2"] = x_int.copy()

        t = min(x_int.shape[-1], residual.shape[-1])
        out_frac = scales[f"{p}.out"]["a_frac_bits"]
        x_int = int_residual_add(
            x_int[..., :t], residual[..., :t], c2_af, skip_frac, out_frac, bits
        )
        intermediates[f"b{i}_res_pre_relu"] = x_int.copy()
        x_int = int_relu(x_int)
        intermediates[f"b{i}_out"] = x_int.copy()
        cur_frac = out_frac

        # Stats
        arr = x_int[0].flatten()
        nz = np.count_nonzero(arr)
        print(
            f"  Block {i}: shape={x_int.shape}, non-zero={nz}/{len(arr)}, "
            f"min={arr.min()}, max={arr.max()}, mean={arr.mean():.1f}, frac={cur_frac}"
        )

    pool_frac = scales["pool"]["a_frac_bits"]
    x_pool = int_avg_pool(x_int, x_int.shape[-1], cur_frac, pool_frac, bits)
    intermediates["pool"] = x_pool.copy()
    cur_frac = pool_frac

    arr = x_pool[0].flatten()
    nz = np.count_nonzero(arr)
    print(f"  Pool: non-zero={nz}/{len(arr)}, min={arr.min()}, max={arr.max()}")

    return intermediates


def run_pytorch_float_inference(x_tcn_float, x_aug_float):
    """Run the actual PyTorch model for ground truth comparison."""
    import torch
    from models.tcn import TCNN_lite

    # Find best model checkpoint
    ckpt_dirs = sorted(Path(ROOT / "weights" / "model_weights").iterdir())
    best_pt = None
    for d in ckpt_dirs:
        p = d / "best_model.pt"
        if p.exists():
            best_pt = p
    if best_pt is None:
        print("WARNING: No PyTorch checkpoint found, skipping float comparison")
        return None

    print(f"  Loading PyTorch model from: {best_pt}")
    model = TCNN_lite()
    state = torch.load(best_pt, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    x_tcn_t = (
        torch.tensor(x_tcn_float, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    )  # (1,1,64)
    x_aug_t = torch.tensor(x_aug_float, dtype=torch.float32).unsqueeze(0)  # (1,24)

    with torch.no_grad():
        y_float = model(x_tcn_t, x_aug_t).numpy()[0]

    return y_float


def run_folded_float_inference(x_tcn_float, x_aug_float):
    """Run FP32 inference through the BN-folded model (same weights used for quantization)."""
    import torch
    from models.tcn import TCNN_lite
    from quantization.quantize_tcnlite import fold_batchnorm, fp32_forward

    ckpt_dirs = sorted(Path(ROOT / "weights" / "model_weights").iterdir())
    best_pt = None
    for d in ckpt_dirs:
        p = d / "best_model.pt"
        if p.exists():
            best_pt = p
    if best_pt is None:
        return None

    model = TCNN_lite()
    state = torch.load(best_pt, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    layers = fold_batchnorm(model)

    x_tcn = np.array(x_tcn_float, dtype=np.float32)[
        np.newaxis, np.newaxis, :
    ]  # (1,1,64)
    x_aug = np.array(x_aug_float, dtype=np.float32)[np.newaxis, :]  # (1,24)

    y = fp32_forward(layers, x_tcn, x_aug)
    return y[0]


def main():
    print("=" * 60)
    print("GOLDEN VECTOR VERIFICATION — PyTorch vs Integer Forward")
    print("=" * 60)

    qweights, scales = load_quantized()
    spi_dir = SPI_EVAL_DIR

    # Step 1: Verify weight HEX files match NPZ
    verify_weight_hex(qweights, spi_dir)

    # Step 2: Build the same inputs as the SPI testbench (seed=42, checkpoint=63)
    seed = 42
    n_samples = 180
    samples, timestamps, ts_fields = build_stream_inputs(n_samples, seed)

    # Simulate ring buffer filling
    ring = np.zeros(64, dtype=np.int64)
    head = 0
    cnt = 0
    p_last = 0
    delta_last = 0
    delta_prev = 0
    delta_pp = 0

    for i in range(64):  # fill to checkpoint 63
        s = int(samples[i])
        prev_p_last = p_last
        ring[head] = s
        head = (head + 1) % 64
        if cnt < 64:
            cnt += 1
        p_last = s
        delta_pp = delta_prev
        delta_prev = delta_last
        delta_last = s - prev_p_last

    window = np.array([ring[(head + j) % 64] for j in range(64)], dtype=np.int64)
    aug = compute_aug_features(window, ts_fields[63], p_last, delta_last, delta_pp)

    # HW-style aug (delta tracking resets with buffer clear)
    hw_p_last = 0
    hw_delta_last = 0
    hw_delta_prev = 0
    hw_delta_pp = 0
    for wi in range(64):
        prev_hw = hw_p_last
        hw_p_last = int(window[wi])
        hw_delta_pp = hw_delta_prev
        hw_delta_prev = hw_delta_last
        hw_delta_last = hw_p_last - prev_hw
    aug_hw = compute_aug_features(
        window, ts_fields[63], hw_p_last, hw_delta_last, hw_delta_pp
    )

    print(
        f"\nWindow: first={window[0]}, last={window[-1]}, "
        f"min={window.min()}, max={window.max()}"
    )
    print(f"Aug (py) vs Aug (hw-sim) diff: {np.max(np.abs(aug - aug_hw))}")
    for k in range(24):
        if aug[k] != aug_hw[k]:
            print(f"  aug[{k}]: py={int(aug[k])} hw={int(aug_hw[k])}")

    # Step 3: Integer forward pass (verbose)
    print("\n" + "=" * 60)
    print("INTEGER FORWARD PASS (Python Reference)")
    print("=" * 60)
    intermediates = verbose_integer_forward(qweights, scales, window, aug_hw)
    y_int = integer_forward_from_int(qweights, scales, window, aug_hw)
    print(f"\nFinal integer output (y_int): {[int(v) for v in y_int]}")

    # Step 4: Run PyTorch float model
    print("\n" + "=" * 60)
    print("PYTORCH FLOAT MODEL COMPARISON")
    print("=" * 60)

    # Convert integer samples to float:
    # The input to the PyTorch model is z-score normalized power data.
    # The quantized input is at Q11, so float_val = int_val / 2^11
    input_frac = scales["input_tcn"]["a_frac_bits"]  # 11
    x_tcn_float = window.astype(np.float64) / (1 << input_frac)

    # Aug features: the BN is folded into FNN layer 0, so we pass raw aug features.
    # But the quantized aug is at Q11 too.
    aug_frac = scales["input_aug"]["a_frac_bits"]  # 11
    x_aug_float = aug_hw.astype(np.float64) / (1 << aug_frac)

    print(
        f"  TCN input float range: [{x_tcn_float.min():.4f}, {x_tcn_float.max():.4f}]"
    )
    print(
        f"  Aug input float range: [{x_aug_float.min():.4f}, {x_aug_float.max():.4f}]"
    )

    # Float with original model (includes BatchNorm)
    y_pytorch = run_pytorch_float_inference(x_tcn_float, x_aug_float)
    if y_pytorch is not None:
        print(f"  PyTorch float output: {y_pytorch}")
        # Convert integer output to float for comparison
        out_frac = scales["fnn.2"]["a_frac_bits"]  # 12
        y_int_float = y_int.astype(np.float64) / (1 << out_frac)
        print(f"  Integer output as float: {y_int_float}")
        print(f"  Max abs error: {np.max(np.abs(y_pytorch - y_int_float)):.6f}")

    # Float with BN-folded model (same weights as quantization)
    y_folded = run_folded_float_inference(x_tcn_float, x_aug_float)
    if y_folded is not None:
        print(f"  BN-folded float output: {y_folded}")
        out_frac = scales["fnn.2"]["a_frac_bits"]
        y_int_float = y_int.astype(np.float64) / (1 << out_frac)
        print(f"  Integer output as float: {y_int_float}")
        print(
            f"  Max abs error (folded vs int): {np.max(np.abs(y_folded - y_int_float)):.6f}"
        )

    # Step 5: Check what the RTL actually produced
    print("\n" + "=" * 60)
    print("RTL SIMULATION RESULTS (from sim_output.log)")
    print("=" * 60)
    rtl_pred_hex = "08cb0ab20dea115f145114451581"
    rtl_y = []
    for i in range(7):
        h = rtl_pred_hex[i * 4 : (i + 1) * 4]
        v = int(h, 16)
        if v >= 0x8000:
            v -= 0x10000
        rtl_y.append(v)
    print(f"  RTL output (int): {rtl_y}")
    out_frac = scales["fnn.2"]["a_frac_bits"]
    rtl_y_float = np.array(rtl_y, dtype=np.float64) / (1 << out_frac)
    print(f"  RTL output (float): {rtl_y_float}")
    if y_folded is not None:
        print(
            f"  Max abs error (folded vs RTL): {np.max(np.abs(y_folded - rtl_y_float)):.6f}"
        )
        print(
            f"  Max abs error (folded vs int): {np.max(np.abs(y_folded - y_int.astype(np.float64) / (1 << out_frac))):.6f}"
        )

    # Step 6: Print summary
    print("\n" + "=" * 60)
    print("CONCLUSION")
    print("=" * 60)
    py_y = np.array([int(v) for v in y_int], dtype=np.int64)
    rtl_y_arr = np.array(rtl_y, dtype=np.int64)
    print(f"  Python golden: {py_y.tolist()}")
    print(f"  RTL output:    {rtl_y_arr.tolist()}")
    print(f"  Diff:          {(rtl_y_arr - py_y).tolist()}")
    if y_folded is not None:
        # Which one is closer to float ground truth?
        py_err = np.max(np.abs(y_folded - py_y.astype(np.float64) / (1 << out_frac)))
        rtl_err = np.max(np.abs(y_folded - rtl_y_float))
        print(f"  Python max error vs float: {py_err:.6f}")
        print(f"  RTL max error vs float:    {rtl_err:.6f}")
        if rtl_err < py_err:
            print(
                "  >>> RTL is CLOSER to the float model — Python golden vectors may be WRONG"
            )
        else:
            print("  >>> Python is CLOSER to the float model — RTL may have a bug")


if __name__ == "__main__":
    main()
