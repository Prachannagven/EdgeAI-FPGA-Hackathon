"""gen_tb_vectors.py — Generate integer golden vectors for RTL testbenches.

Runs N_CASES input examples through the full INT16 integer-only forward pass
and records every intermediate value at every primitive boundary.  Output is
written to tb/golden/tb_vectors/ as:

  manifest.json             — trace-node descriptions, frac_bits, shapes
  sample_NNNN/
    vectors.json            — all intermediates for one sample (nested lists of ints)
    <node>.hex              — flat two's complement hex, one line per element,
                              suitable for $readmemh / $readmemb

Hex width: INT16 → 4 hex chars  |  INT32 → 8 hex chars

Usage:
  python -m src.quantization.gen_tb_vectors \\
      --checkpoint weights/model_weights/tcnn_lite_20260307_092156/best_model.pt \\
      [--n-cases 4] [--calib-samples 500] [--sample-offset 0]
"""

import argparse
import json
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from models.tcn import (
    AUG_DIM,
    TCN_SEQ_LEN,
    TCNN_lite,
    GPUDataStore,
    _HORIZON_LABELS,
    preprocess_df,
)
import torch

from src.quantization.quantize_tcnlite import (
    fold_batchnorm,
    calibrate,
    compute_scales,
    quantize_weights,
    # integer primitives (re-used directly)
    _asr,
    _saturate,
    int_relu,
)

_DATA_PATH = _ROOT / "data" / "household_clean.csv"
_OUT_DIR = _ROOT / "tb" / "golden" / "tb_vectors"


# ─────────────────────────────────────────────────────────────────────────────
# Trace helpers
# ─────────────────────────────────────────────────────────────────────────────


def _hex_list(arr: np.ndarray, bits: int) -> list[str]:
    """Return flat two's-complement hex strings for every element of arr.

    Negative values are represented in two's complement (e.g. -1 → 'ffff'
    for 16-bit).  Width is always bits//4 hex digits.
    """
    mask = (1 << bits) - 1
    hex_chars = bits // 4
    return [f"{int(v) & mask:0{hex_chars}x}" for v in arr.flatten()]


def _node(arr: np.ndarray, frac_bits: int, bits: int, description: str) -> dict:
    """Pack an array into the standard trace-node dict.

    arr  — numpy int array, batch dimension already removed (shape has no B).
    frac — Q-format fractional bits for this node.
    bits — register width (16 or 32).
    """
    return {
        "description": description,
        "frac_bits": frac_bits,
        "dtype": f"int{bits}",
        "shape": list(arr.shape),
        "data": arr.tolist(),
        "hex": _hex_list(arr, bits),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Integer primitives – instrumented wrappers
# ─────────────────────────────────────────────────────────────────────────────


def _int_conv1d_traced(
    x_int: np.ndarray,  # (1, C_in, T) — single sample batch
    w_int: np.ndarray,  # (C_out, C_in, K)
    b_int: np.ndarray,  # (C_out,) int32
    dilation: int,
    in_frac: int,
    w_frac: int,
    out_frac: int,
    bits: int,
) -> tuple[np.ndarray, np.ndarray]:
    """INT conv1d.  Returns (output int array, raw accumulator before shift)."""
    _, C_in, T = x_int.shape
    C_out, _, K = w_int.shape
    pad = (K - 1) * dilation

    x_pad = np.pad(x_int.astype(np.int64), ((0, 0), (0, 0), (pad, 0)), mode="constant")
    T_out = x_pad.shape[-1] - (K - 1) * dilation
    acc = np.zeros((1, C_out, T_out), dtype=np.int64)

    w = w_int.astype(np.int64)
    for oc in range(C_out):
        for ic in range(C_in):
            for ki in range(K):
                offset = ki * dilation
                acc[:, oc, :] += x_pad[:, ic, offset : offset + T_out] * w[oc, ic, ki]
        acc[:, oc, :] += b_int[oc].astype(np.int64)

    # acc is at Q(in_frac + w_frac); requantize to Q(out_frac)
    shift = in_frac + w_frac - out_frac
    raw_acc = acc.copy()  # pre-shift for reference
    out = _saturate(_asr(acc, shift), bits)
    return out, raw_acc


def _int_linear_traced(
    x_int: np.ndarray,  # (1, D_in)
    w_int: np.ndarray,  # (D_out, D_in)
    b_int: np.ndarray,  # (D_out,) int32
    in_frac: int,
    w_frac: int,
    out_frac: int,
    bits: int,
) -> tuple[np.ndarray, np.ndarray]:
    """INT linear.  Returns (output int array, raw accumulator before shift)."""
    acc = x_int.astype(np.int64) @ w_int.astype(np.int64).T  # (1, D_out)
    acc += b_int.astype(np.int64)[None, :]
    raw_acc = acc.copy()
    shift = in_frac + w_frac - out_frac
    out = _saturate(_asr(acc, shift), bits)
    return out, raw_acc


def _int_avg_pool_traced(
    x_int: np.ndarray,  # (1, C, T)
    length: int,
    in_frac: int,
    out_frac: int,
    bits: int,
) -> tuple[np.ndarray, np.ndarray]:
    """INT avg pool.  Returns (output int (1,C), sum int (1,C))."""
    s = x_int.astype(np.int64).sum(axis=-1)  # (1, C) — sum at Q(in_frac)
    S = 16
    recip = ((1 << S) + length - 1) // length  # ceil(2^S / length) — pure int
    result = (s * recip) >> S
    shift = in_frac - out_frac
    if shift > 0:
        result = _asr(result, shift)
    elif shift < 0:
        result = result << (-shift)
    return _saturate(result, bits), s


def _int_residual_add_traced(
    a_int: np.ndarray,
    b_int: np.ndarray,
    a_frac: int,
    b_frac: int,
    out_frac: int,
    bits: int,
) -> np.ndarray:
    a_shift = a_frac - out_frac
    b_shift = b_frac - out_frac
    a64 = a_int.astype(np.int64)
    b64 = b_int.astype(np.int64)
    if a_shift > 0:
        a64 = _asr(a64, a_shift)
    elif a_shift < 0:
        a64 = a64 << (-a_shift)
    if b_shift > 0:
        b64 = _asr(b64, b_shift)
    elif b_shift < 0:
        b64 = b64 << (-b_shift)
    return _saturate(a64 + b64, bits)


# ─────────────────────────────────────────────────────────────────────────────
# Full instrumented integer forward pass
# ─────────────────────────────────────────────────────────────────────────────


def instrumented_integer_forward(
    qweights: dict,
    scales: dict,
    bits: int,
    x_tcn_fp: np.ndarray,  # (1, 1, T) single sample
    x_aug_fp: np.ndarray,  # (1, 24) single sample
) -> tuple[np.ndarray, OrderedDict]:
    """Run integer-only inference on a single sample, recording every trace node.

    Returns:
        y_fp    — (1, 7) fp64 dequantized output
        trace   — OrderedDict of {node_name: node_dict} (see _node())
    """
    trace = OrderedDict()
    Q_MAX = (1 << (bits - 1)) - 1
    Q_MIN = -(1 << (bits - 1))

    # ── Input quantization ────────────────────────────────────────────
    tcn_a_frac = scales["input_tcn"]["a_frac_bits"]
    x_int = np.clip(np.round(x_tcn_fp * (1 << tcn_a_frac)), Q_MIN, Q_MAX).astype(
        np.int64
    )

    aug_a_frac = scales["input_aug"]["a_frac_bits"]
    x_aug_int = np.clip(np.round(x_aug_fp * (1 << aug_a_frac)), Q_MIN, Q_MAX).astype(
        np.int64
    )

    # Remove batch dim for tracing (re-add as needed for computation)
    trace["input.tcn"] = _node(
        x_int[0],  # (1, T)
        tcn_a_frac,
        bits,
        f"Quantized TCN input — z-score normalised power, Q({tcn_a_frac})",
    )
    trace["input.aug"] = _node(
        x_aug_int[0],  # (24,)
        aug_a_frac,
        bits,
        f"Quantized aug features (aug_bn pre-folded into fnn.0), Q({aug_a_frac})",
    )

    cur_frac = tcn_a_frac

    # ── TCN blocks ────────────────────────────────────────────────────
    for i in range(3):
        prefix = f"tcn.b{i}"
        dilation = 2**i

        # — Skip path ——————————————————————————————————————————————————
        if f"{prefix}.skip" in scales:
            skip_w_frac = scales[f"{prefix}.skip"]["w_frac_bits"]
            skip_a_frac = scales[f"{prefix}.skip"]["a_frac_bits"]
            residual, skip_acc = _int_conv1d_traced(
                x_int,
                qweights[f"{prefix}.skip.weight"],
                qweights[f"{prefix}.skip.bias"],
                dilation=1,
                in_frac=cur_frac,
                w_frac=skip_w_frac,
                out_frac=skip_a_frac,
                bits=bits,
            )
            skip_frac = skip_a_frac
            trace[f"{prefix}.skip.in"] = _node(
                x_int[0],
                cur_frac,
                bits,
                f"Input to skip projection conv (same as block input), Q({cur_frac})",
            )
            trace[f"{prefix}.skip.acc"] = _node(
                skip_acc[0],
                cur_frac + skip_w_frac,
                64,
                f"Skip conv raw accumulator at Q({cur_frac}+{skip_w_frac}={cur_frac+skip_w_frac}) before shift",
            )
            trace[f"{prefix}.skip.out"] = _node(
                residual[0],
                skip_a_frac,
                bits,
                f"Skip conv output after requantize, Q({skip_a_frac})",
            )
        else:
            residual = x_int
            skip_frac = cur_frac
            trace[f"{prefix}.skip.out"] = _node(
                residual[0],
                cur_frac,
                bits,
                f"Identity skip (no projection), Q({cur_frac})",
            )

        # — Conv1 → ReLU ———————————————————————————————————————————————
        c1_w_frac = scales[f"{prefix}.conv1"]["w_frac_bits"]
        c1_a_frac = scales[f"{prefix}.conv1"]["a_frac_bits"]
        conv1_in = x_int.copy()

        x_int, c1_acc = _int_conv1d_traced(
            x_int,
            qweights[f"{prefix}.conv1.weight"],
            qweights[f"{prefix}.conv1.bias"],
            dilation=dilation,
            in_frac=cur_frac,
            w_frac=c1_w_frac,
            out_frac=c1_a_frac,
            bits=bits,
        )
        trace[f"{prefix}.conv1.in"] = _node(
            conv1_in[0],
            cur_frac,
            bits,
            f"Conv1 input, dilation={dilation}, Q({cur_frac})",
        )
        trace[f"{prefix}.conv1.acc"] = _node(
            c1_acc[0],
            cur_frac + c1_w_frac,
            64,
            f"Conv1 raw accumulator at Q({cur_frac}+{c1_w_frac}={cur_frac+c1_w_frac}) before shift",
        )
        trace[f"{prefix}.conv1.out"] = _node(
            x_int[0], c1_a_frac, bits, f"Conv1 output after requantize, Q({c1_a_frac})"
        )
        x_int = int_relu(x_int)
        trace[f"{prefix}.conv1.relu"] = _node(
            x_int[0],
            c1_a_frac,
            bits,
            f"Conv1 post-ReLU (sign-bit zero), Q({c1_a_frac})",
        )

        # — Conv2 ——————————————————————————————————————————————————————
        c2_w_frac = scales[f"{prefix}.conv2"]["w_frac_bits"]
        c2_a_frac = scales[f"{prefix}.conv2"]["a_frac_bits"]
        conv2_in = x_int.copy()

        x_int, c2_acc = _int_conv1d_traced(
            x_int,
            qweights[f"{prefix}.conv2.weight"],
            qweights[f"{prefix}.conv2.bias"],
            dilation=dilation,
            in_frac=c1_a_frac,  # input is conv1+relu output
            w_frac=c2_w_frac,
            out_frac=c2_a_frac,
            bits=bits,
        )
        trace[f"{prefix}.conv2.in"] = _node(
            conv2_in[0],
            c1_a_frac,
            bits,
            f"Conv2 input (conv1 relu output), dilation={dilation}, Q({c1_a_frac})",
        )
        trace[f"{prefix}.conv2.acc"] = _node(
            c2_acc[0],
            c1_a_frac + c2_w_frac,
            64,
            f"Conv2 raw accumulator at Q({c1_a_frac}+{c2_w_frac}={c1_a_frac+c2_w_frac}) before shift",
        )
        trace[f"{prefix}.conv2.out"] = _node(
            x_int[0], c2_a_frac, bits, f"Conv2 output after requantize, Q({c2_a_frac})"
        )

        # — Residual add → ReLU ————————————————————————————————————————
        t = min(x_int.shape[-1], residual.shape[-1])
        out_frac = scales[f"{prefix}.out"]["a_frac_bits"]
        res_sum = _int_residual_add_traced(
            x_int[..., :t],
            residual[..., :t],
            a_frac=c2_a_frac,
            b_frac=skip_frac,
            out_frac=out_frac,
            bits=bits,
        )
        trace[f"{prefix}.res_add.out"] = _node(
            res_sum[0],
            out_frac,
            bits,
            f"Residual add (conv2 + skip) after Q-align + saturate, Q({out_frac})",
        )
        x_int = int_relu(res_sum)
        trace[f"{prefix}.out"] = _node(
            x_int[0],
            out_frac,
            bits,
            f"Block {i} output after final ReLU, Q({out_frac})",
        )
        cur_frac = out_frac

    # ── Average pool ──────────────────────────────────────────────────
    T_len = x_int.shape[-1]
    pool_frac = scales["pool"]["a_frac_bits"]
    pool_out, pool_sum = _int_avg_pool_traced(
        x_int, T_len, in_frac=cur_frac, out_frac=pool_frac, bits=bits
    )
    trace["pool.in"] = _node(
        x_int[0],
        cur_frac,
        bits,
        f"Avg pool input (TCN block 2 output), shape (C,T), Q({cur_frac})",
    )
    trace["pool.sum"] = _node(
        pool_sum[0],
        cur_frac,
        64,
        f"Avg pool sum over T={T_len} time steps, Q({cur_frac}) — "
        f"divide by {T_len} via reciprocal multiply",
    )
    trace["pool.out"] = _node(
        pool_out[0],
        pool_frac,
        bits,
        f"Avg pool output (mean over {T_len} steps), Q({pool_frac})",
    )
    x_int = pool_out
    cur_frac = pool_frac

    # ── Concat ────────────────────────────────────────────────────────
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

    x_int = np.concatenate([tcn_part, aug_part], axis=-1)  # (1, 88)
    trace["concat.tcn_part"] = _node(
        tcn_part[0],
        concat_frac,
        bits,
        f"Pooled TCN features rescaled to concat Q({concat_frac})",
    )
    trace["concat.aug_part"] = _node(
        aug_part[0],
        concat_frac,
        bits,
        f"Aug features rescaled to concat Q({concat_frac})",
    )
    trace["concat.out"] = _node(
        x_int[0],
        concat_frac,
        bits,
        f"Concatenated [tcn(64) | aug(24)] = 88-dim feature vector, Q({concat_frac})",
    )
    cur_frac = concat_frac

    # ── FNN layers ────────────────────────────────────────────────────
    for j, name in enumerate(["fnn.0", "fnn.1", "fnn.2"]):
        w_frac = scales[name]["w_frac_bits"]
        a_frac = scales[name]["a_frac_bits"]
        fnn_in = x_int.copy()

        x_int, fnn_acc = _int_linear_traced(
            x_int,
            qweights[f"{name}.weight"],
            qweights[f"{name}.bias"],
            in_frac=cur_frac,
            w_frac=w_frac,
            out_frac=a_frac,
            bits=bits,
        )
        trace[f"{name}.in"] = _node(
            fnn_in[0], cur_frac, bits, f"FNN layer {j} input, Q({cur_frac})"
        )
        trace[f"{name}.acc"] = _node(
            fnn_acc[0],
            cur_frac + w_frac,
            64,
            f"FNN layer {j} raw accumulator at Q({cur_frac}+{w_frac}={cur_frac+w_frac}) before shift",
        )
        trace[f"{name}.out"] = _node(
            x_int[0],
            a_frac,
            bits,
            f"FNN layer {j} output after requantize, Q({a_frac})",
        )
        if j < 2:
            x_int = int_relu(x_int)
            trace[f"{name}.relu"] = _node(
                x_int[0], a_frac, bits, f"FNN layer {j} post-ReLU, Q({a_frac})"
            )
        cur_frac = a_frac

    # ── Dequantize output ────────────────────────────────────────────
    out_frac = scales["fnn.2"]["a_frac_bits"]
    y_fp = x_int.astype(np.float64) / (1 << out_frac)
    trace["output.int"] = _node(
        x_int[0],
        out_frac,
        bits,
        f"Final integer output — 7 horizon predictions, Q({out_frac})",
    )
    trace["output.fp"] = {
        "description": "Dequantized FP64 predictions in normalised units",
        "frac_bits": None,
        "dtype": "float64",
        "shape": [7],
        "data": y_fp[0].tolist(),
        "hex": None,
        "horizons": _HORIZON_LABELS,
    }

    return y_fp, trace


# ─────────────────────────────────────────────────────────────────────────────
# Manifest builder
# ─────────────────────────────────────────────────────────────────────────────


def _build_manifest(
    trace: OrderedDict, qweights: dict, scales: dict, bits: int
) -> dict:
    """Build manifest.json — per-node metadata + weight shapes/frac_bits."""
    nodes = {}
    for name, node in trace.items():
        nodes[name] = {
            "description": node["description"],
            "frac_bits": node["frac_bits"],
            "dtype": node["dtype"],
            "shape": node["shape"],
        }

    weight_info = {}
    for key, arr in qweights.items():
        layer = key.rsplit(".", 1)[0]
        kind = key.rsplit(".", 1)[1]
        if layer not in weight_info:
            weight_info[layer] = {}
        target_bits = bits if kind == "weight" else 32
        if kind == "weight":
            frac = scales[layer]["w_frac_bits"]
        else:
            in_f = None
            # look up input frac from scales (best-effort)
            for node_name, node_data in scales.items():
                if node_name == layer:
                    w_f = node_data.get("w_frac_bits", 0)
                    # bias is at Q(in_frac + w_frac), compute in_frac from the
                    # _get_input_frac logic — encoded in scales as activation keys
                    break
            frac = None  # bias frac is in_frac+w_frac; see quantize_tcnlite._get_input_frac
        weight_info[layer][kind] = {
            "dtype": f"int{target_bits}",
            "shape": list(arr.shape),
            "frac_bits": frac,
        }

    return {
        "description": (
            "Integer golden vectors for TCNN_lite INT{bits} inference. "
            "All intermediate activation tensors captured at every primitive "
            "boundary. B (batch) dimension removed — each sample is independent."
        ).format(bits=bits),
        "bits": bits,
        "horizons": _HORIZON_LABELS,
        "tcn_seq_len": int(TCN_SEQ_LEN),
        "aug_dim": int(AUG_DIM),
        "nodes": nodes,
        "weights": weight_info,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Write helpers
# ─────────────────────────────────────────────────────────────────────────────


def _write_sample(out_dir: Path, sample_idx: int, trace: OrderedDict, y_fp: np.ndarray):
    sdir = out_dir / f"sample_{sample_idx:04d}"
    sdir.mkdir(parents=True, exist_ok=True)

    # Write one .hex file per node (skip non-integer nodes)
    for name, node in trace.items():
        if node.get("hex") is None:
            continue
        safe_name = name.replace(".", "_")
        hex_file = sdir / f"{safe_name}.hex"
        hex_file.write_text("\n".join(node["hex"]) + "\n")

    # Write compact vectors.json (strip hex to keep file manageable; hex is in .hex files)
    compact_trace = {}
    for name, node in trace.items():
        entry = {k: v for k, v in node.items() if k != "hex"}
        compact_trace[name] = entry

    vectors = {
        "sample_index": sample_idx,
        "fp32_predictions": {
            h: float(y_fp[0, j]) for j, h in enumerate(_HORIZON_LABELS)
        },
        "trace": compact_trace,
    }
    (sdir / "vectors.json").write_text(
        json.dumps(
            vectors,
            indent=2,
            default=lambda x: x.tolist() if hasattr(x, "tolist") else x,
        )
    )
    return sdir


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--checkpoint", required=True, help="Path to best_model.pt checkpoint"
    )
    ap.add_argument("--n-cases", type=int, default=4, help="Number of example cases")
    ap.add_argument(
        "--calib-samples", type=int, default=500, help="Calibration set size"
    )
    ap.add_argument(
        "--sample-offset", type=int, default=0, help="Start index into dataset"
    )
    ap.add_argument("--bits", type=int, default=16, choices=[8, 16])
    ap.add_argument("--data", default=str(_DATA_PATH))
    ap.add_argument("--out-dir", default=str(_OUT_DIR))
    args = ap.parse_args()

    bits = args.bits
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load model ──────────────────────────────────────────────────
    print(f"Loading checkpoint: {args.checkpoint}")
    model = TCNN_lite()
    model.load_state_dict(
        torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    )
    model.eval()

    # ── Fold BN ─────────────────────────────────────────────────────
    print("Folding BatchNorm …")
    layers = fold_batchnorm(model)

    # ── Load data ───────────────────────────────────────────────────
    print(f"Loading data: {args.data}")
    df = preprocess_df(pd.read_csv(args.data))
    total = args.calib_samples + args.n_cases + args.sample_offset
    store = GPUDataStore(df, num_samples=total, train=True, val_split=0.0)

    x_tcn_all = store.x_tcn.numpy()  # (N, 1, T)
    x_aug_all = store.x_aug.numpy()  # (N, 24)

    # ── Calibrate ───────────────────────────────────────────────────
    print(f"Calibrating on {args.calib_samples} samples …")
    x_tcn_cal = x_tcn_all[: args.calib_samples]
    x_aug_cal = x_aug_all[: args.calib_samples]
    ranges = calibrate(layers, x_tcn_cal, x_aug_cal)
    scales = compute_scales(ranges, layers, bits)

    # ── Quantize weights ────────────────────────────────────────────
    print("Quantizing weights …")
    qweights = quantize_weights(layers, scales, bits)

    # ── Build and write manifest ────────────────────────────────────
    # We need a trace template to describe all nodes - run one dummy forward
    offset = args.calib_samples + args.sample_offset
    x0_tcn = x_tcn_all[offset : offset + 1]
    x0_aug = x_aug_all[offset : offset + 1]
    _, trace_tmpl = instrumented_integer_forward(qweights, scales, bits, x0_tcn, x0_aug)
    manifest = _build_manifest(trace_tmpl, qweights, scales, bits)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote: {out_dir / 'manifest.json'}")

    # ── Write per-sample vectors ────────────────────────────────────
    print(f"\nGenerating {args.n_cases} example cases …\n")
    for case_idx in range(args.n_cases):
        src_idx = offset + case_idx
        x_tcn = x_tcn_all[src_idx : src_idx + 1]
        x_aug = x_aug_all[src_idx : src_idx + 1]

        y_fp, trace = instrumented_integer_forward(qweights, scales, bits, x_tcn, x_aug)

        sdir = _write_sample(out_dir, case_idx, trace, y_fp)
        n_nodes = len(trace)
        n_hex = sum(1 for n in trace.values() if n.get("hex") is not None)
        print(
            f"  sample_{case_idx:04d}  →  {n_nodes} trace nodes, "
            f"{n_hex} .hex files  [{sdir}]"
        )
        print(
            f"             predictions: "
            + "  ".join(f"{h}={y_fp[0,j]:+.4f}" for j, h in enumerate(_HORIZON_LABELS))
        )

    print(f"\nDone.  Output → {out_dir}")
    print("\nUsage in Verilog testbench:")
    print('  $readmemh("tb/golden/tb_vectors/sample_0000/input_tcn.hex", mem_tcn);')
    print(
        '  $readmemh("tb/golden/tb_vectors/sample_0000/fnn_2_out.hex",  expected_out);'
    )


if __name__ == "__main__":
    main()
