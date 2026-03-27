"""Simulate the effect of capping the accumulator to a single DSP48E1's width.

A Xilinx DSP48E1 provides:
  - 25×18-bit signed multiplier (covers 16×16 → 32-bit product)
  - 48-bit accumulator (P register)

This script re-runs INT16 integer inference with the accumulator saturated
to various bit-widths (20, 32, 40, 48, 64) and reports MAE at each.

Usage:
    python -m src.quantization.simulate_dsp_cap \
        --checkpoint weights/model_weights/tcnn_lite_20260307_092156/best_model.pt
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from models.tcn import TCNN_lite, GPUDataStore, _HORIZON_LABELS, preprocess_df
from quantization.quantize_tcnlite import (
    fold_batchnorm,
    calibrate,
    compute_scales,
    quantize_weights,
    _saturate,
    _asr,
    _requantize,
    int_relu,
    int_avg_pool,
    int_residual_add,
)

import torch

# ── Accumulator-capped MAC primitives ─────────────────────────────────────────


def _sat_acc(acc: np.ndarray, acc_bits: int) -> np.ndarray:
    """Saturate accumulator to signed acc_bits range (emulates overflow)."""
    lo = -(1 << (acc_bits - 1))
    hi = (1 << (acc_bits - 1)) - 1
    return np.clip(acc, lo, hi)


def int_conv1d_capped(
    x_int, w_int, b_int, dilation, in_frac, w_frac, out_frac, bits, acc_bits
):
    """int_conv1d with accumulator saturated to acc_bits after every add."""
    B, C_in, T = x_int.shape
    C_out, _, K = w_int.shape
    pad = (K - 1) * dilation

    x_pad = np.pad(x_int.astype(np.int64), ((0, 0), (0, 0), (pad, 0)), mode="constant")
    T_out = x_pad.shape[-1] - (K - 1) * dilation
    acc = np.zeros((B, C_out, T_out), dtype=np.int64)

    w = w_int.astype(np.int64)
    for oc in range(C_out):
        for ic in range(C_in):
            for ki in range(K):
                offset = ki * dilation
                acc[:, oc, :] += x_pad[:, ic, offset : offset + T_out] * w[oc, ic, ki]
                acc[:, oc, :] = _sat_acc(acc[:, oc, :], acc_bits)
        acc[:, oc, :] += b_int[oc].astype(np.int64)
        acc[:, oc, :] = _sat_acc(acc[:, oc, :], acc_bits)

    shift = in_frac + w_frac - out_frac
    return _requantize(acc, shift, bits)


def int_linear_capped(x_int, w_int, b_int, in_frac, w_frac, out_frac, bits, acc_bits):
    """int_linear with accumulator saturated to acc_bits after every add.

    For a proper simulation, we do the dot product element-by-element
    instead of using matmul, so we can saturate after each term.
    """
    B, D_in = x_int.shape
    D_out = w_int.shape[0]
    acc = np.zeros((B, D_out), dtype=np.int64)

    x64 = x_int.astype(np.int64)
    w64 = w_int.astype(np.int64)

    for k in range(D_in):
        acc += x64[:, k : k + 1] * w64[:, k]  # (B, D_out)
        acc = _sat_acc(acc, acc_bits)
    acc += b_int.astype(np.int64)[None, :]
    acc = _sat_acc(acc, acc_bits)

    shift = in_frac + w_frac - out_frac
    return _requantize(acc, shift, bits)


# ── Full forward with capped accumulators ─────────────────────────────────────


def integer_forward_capped(qweights, scales, bits, x_tcn_fp, x_aug_fp, acc_bits):
    """Same as integer_forward but with accumulator capped to acc_bits."""
    Q_MAX = (1 << (bits - 1)) - 1
    Q_MIN = -(1 << (bits - 1))

    tcn_a_frac = scales["input_tcn"]["a_frac_bits"]
    x_int = np.clip(np.round(x_tcn_fp * (1 << tcn_a_frac)), Q_MIN, Q_MAX).astype(
        np.int64
    )

    aug_a_frac = scales["input_aug"]["a_frac_bits"]
    x_aug_int = np.clip(np.round(x_aug_fp * (1 << aug_a_frac)), Q_MIN, Q_MAX).astype(
        np.int64
    )

    cur_frac = tcn_a_frac

    for i in range(3):
        prefix = f"tcn.b{i}"
        dilation = 2**i

        if f"{prefix}.skip" in scales:
            skip_w_frac = scales[f"{prefix}.skip"]["w_frac_bits"]
            skip_a_frac = scales[f"{prefix}.skip"]["a_frac_bits"]
            residual = int_conv1d_capped(
                x_int,
                qweights[f"{prefix}.skip.weight"],
                qweights[f"{prefix}.skip.bias"],
                dilation=1,
                in_frac=cur_frac,
                w_frac=skip_w_frac,
                out_frac=skip_a_frac,
                bits=bits,
                acc_bits=acc_bits,
            )
            skip_frac = skip_a_frac
        else:
            residual = x_int
            skip_frac = cur_frac

        c1_w_frac = scales[f"{prefix}.conv1"]["w_frac_bits"]
        c1_a_frac = scales[f"{prefix}.conv1"]["a_frac_bits"]
        x_int = int_conv1d_capped(
            x_int,
            qweights[f"{prefix}.conv1.weight"],
            qweights[f"{prefix}.conv1.bias"],
            dilation=dilation,
            in_frac=cur_frac,
            w_frac=c1_w_frac,
            out_frac=c1_a_frac,
            bits=bits,
            acc_bits=acc_bits,
        )
        x_int = int_relu(x_int)

        c2_w_frac = scales[f"{prefix}.conv2"]["w_frac_bits"]
        c2_a_frac = scales[f"{prefix}.conv2"]["a_frac_bits"]
        x_int = int_conv1d_capped(
            x_int,
            qweights[f"{prefix}.conv2.weight"],
            qweights[f"{prefix}.conv2.bias"],
            dilation=dilation,
            in_frac=c1_a_frac,
            w_frac=c2_w_frac,
            out_frac=c2_a_frac,
            bits=bits,
            acc_bits=acc_bits,
        )

        t = min(x_int.shape[-1], residual.shape[-1])
        out_frac_val = scales[f"{prefix}.out"]["a_frac_bits"]
        x_int = int_residual_add(
            x_int[..., :t],
            residual[..., :t],
            a_frac=c2_a_frac,
            b_frac=skip_frac,
            out_frac=out_frac_val,
            bits=bits,
        )
        x_int = int_relu(x_int)
        cur_frac = out_frac_val

    T_len = x_int.shape[-1]
    pool_frac = scales["pool"]["a_frac_bits"]
    x_int = int_avg_pool(x_int, T_len, in_frac=cur_frac, out_frac=pool_frac, bits=bits)
    cur_frac = pool_frac

    concat_frac = scales["concat"]["a_frac_bits"]
    pool_shift = cur_frac - concat_frac
    if pool_shift > 0:
        tcn_part = _saturate(_asr(x_int, pool_shift), bits)
    elif pool_shift < 0:
        tcn_part = _saturate(x_int.astype(np.int64) << (-pool_shift), bits)
    else:
        tcn_part = x_int

    aug_shift = aug_a_frac - concat_frac
    if aug_shift > 0:
        aug_part = _saturate(_asr(x_aug_int, aug_shift), bits)
    elif aug_shift < 0:
        aug_part = _saturate(x_aug_int.astype(np.int64) << (-aug_shift), bits)
    else:
        aug_part = x_aug_int

    x_int = np.concatenate([tcn_part, aug_part], axis=-1)
    cur_frac = concat_frac

    for j, name in enumerate(["fnn.0", "fnn.1", "fnn.2"]):
        w_frac = scales[name]["w_frac_bits"]
        a_frac = scales[name]["a_frac_bits"]
        x_int = int_linear_capped(
            x_int,
            qweights[f"{name}.weight"],
            qweights[f"{name}.bias"],
            in_frac=cur_frac,
            w_frac=w_frac,
            out_frac=a_frac,
            bits=bits,
            acc_bits=acc_bits,
        )
        if j < 2:
            x_int = int_relu(x_int)
        cur_frac = a_frac

    out_frac = scales["fnn.2"]["a_frac_bits"]
    return x_int.astype(np.float64) / (1 << out_frac)


# ── Main ──────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Simulate accumulator width caps on INT16 inference"
    )
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data", type=str, default=None)
    parser.add_argument(
        "--samples",
        type=int,
        default=500,
        help="Eval samples (keep small — element-wise MAC is slow)",
    )
    parser.add_argument("--calib-samples", type=int, default=500)
    args = parser.parse_args()

    data_path = args.data or str(_ROOT / "data" / "household_clean.csv")
    bits = 16

    # Load model & fold BN
    model = TCNN_lite()
    model.load_state_dict(
        torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    )
    model.eval()
    layers = fold_batchnorm(model)

    # Load data
    df = preprocess_df(pd.read_csv(data_path))
    store = GPUDataStore(
        df, num_samples=args.calib_samples + args.samples, train=True, val_split=0.0
    )
    n_calib = min(args.calib_samples, len(store))
    n_eval = min(args.samples, len(store) - n_calib)

    x_tcn_all = store.x_tcn.numpy()
    x_aug_all = store.x_aug.numpy()
    y_all = store.y.numpy()

    x_tcn_calib = x_tcn_all[:n_calib]
    x_aug_calib = x_aug_all[:n_calib]
    x_tcn_eval = x_tcn_all[n_calib : n_calib + n_eval]
    x_aug_eval = x_aug_all[n_calib : n_calib + n_eval]
    y_eval = y_all[n_calib : n_calib + n_eval]

    # Calibrate & quantize
    ranges = calibrate(layers, x_tcn_calib, x_aug_calib)
    scales = compute_scales(ranges, layers, bits)
    qw = quantize_weights(layers, scales, bits)

    # ── Sweep accumulator widths ──────────────────────────────────────
    acc_widths = [20, 32, 40, 48, 64]

    print("=" * 78)
    print("DSP Accumulator Width Simulation  (INT16 weights & activations)")
    print("=" * 78)
    print(f"Eval samples: {n_eval}")
    print()

    results = {}
    for aw in acc_widths:
        print(f"Running with acc_bits={aw} …", end=" ", flush=True)
        preds = []
        batch_sz = 128
        for start in range(0, n_eval, batch_sz):
            end = min(start + batch_sz, n_eval)
            p = integer_forward_capped(
                qw,
                scales,
                bits,
                x_tcn_eval[start:end],
                x_aug_eval[start:end],
                acc_bits=aw,
            )
            preds.append(p)
        pred = np.concatenate(preds, axis=0)
        mae = np.abs(pred - y_eval).mean(axis=0)
        results[aw] = mae
        print(f"mean MAE = {mae.mean():.4f}")

    # ── Print comparison table ────────────────────────────────────────
    print()
    print("=" * 78)
    header_parts = [f"{'Horizon':>8}"]
    for aw in acc_widths:
        lbl = f"{aw}-bit"
        header_parts.append(f"{lbl:>10}")
    header = "  ".join(header_parts)
    print(header)
    print("-" * len(header))

    ref = results[64]  # 64-bit is uncapped reference
    for idx, lbl in enumerate(_HORIZON_LABELS):
        parts = [f"{lbl:>8}"]
        for aw in acc_widths:
            v = results[aw][idx]
            parts.append(f"{v:10.4f}")
        print("  ".join(parts))

    print("-" * len(header))
    parts = [f"{'mean':>8}"]
    for aw in acc_widths:
        v = results[aw].mean()
        parts.append(f"{v:10.4f}")
    print("  ".join(parts))

    # ── Degradation vs 64-bit ─────────────────────────────────────────
    print()
    print("Degradation vs 64-bit (uncapped) accumulator:")
    header2_parts = [f"{'Horizon':>8}"]
    for aw in acc_widths[:-1]:
        header2_parts.append(f"{aw}-bit Δ%".rjust(10))
    header2 = "  ".join(header2_parts)
    print(header2)
    print("-" * len(header2))
    for idx, lbl in enumerate(_HORIZON_LABELS):
        parts = [f"{lbl:>8}"]
        for aw in acc_widths[:-1]:
            delta = (
                (results[aw][idx] - ref[idx]) / ref[idx] * 100 if ref[idx] > 0 else 0
            )
            parts.append(f"{delta:+9.1f}%")
        print("  ".join(parts))
    parts = [f"{'mean':>8}"]
    for aw in acc_widths[:-1]:
        delta = (
            (results[aw].mean() - ref.mean()) / ref.mean() * 100
            if ref.mean() > 0
            else 0
        )
        parts.append(f"{delta:+9.1f}%")
    print("  ".join(parts))

    print()
    print("DSP48E1 native accumulator = 48 bits.")
    print("If 48-bit matches 64-bit, a single DSP per MAC is sufficient.")


if __name__ == "__main__":
    main()
