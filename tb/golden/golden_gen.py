#!/usr/bin/env python3
"""golden_gen.py — Generate golden-reference hex files for Phase 6 verification.

Exports:
  tb/golden/nn_weights/     — Per-port INT8 hex files for $readmemh loading
  tb/golden/input_data/     — Input sample + timestamp hex files
  tb/golden/expected/       — Expected neural & tree predictions per horizon

Phase 6 additions:
  - INT8 quantized inference matching RTL arithmetic exactly
  - Per-layer activations dump for debugging
  - Golden neural outputs (repr, predictions) for RTL comparison
  - Golden tree predictions using real repr features

Usage:
  python3 tb/golden/golden_gen.py [--data-offset 2000] [--n-windows 2]
"""

import os, sys, json, argparse, pickle, io
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants matching RTL parameters
# ---------------------------------------------------------------------------
SEQ_LEN = 50
HIDDEN = 16
K = 3
REPR_DIM = 64
FNN_HIDDEN = 128
N_AUG = 42
N_HEADS = 6
HEAD_DIM = 16
POOL_DIM = HIDDEN * 8  # 128
FNN_IN = POOL_DIM + 2 + N_AUG  # 172
N_FEATS_TREE = 106  # 42 aug + 64 repr
THRESH_FRAC = 7
LEAF_FRAC = 13

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
try:
    import torch

    class CPUUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "torch.storage" and name == "_load_from_bytes":
                return lambda b: torch.load(
                    io.BytesIO(b), map_location="cpu", weights_only=False
                )
            return super().find_class(module, name)

except ImportError:
    torch = None
    CPUUnpickler = pickle.Unpickler


def to_int8(val_float, frac_bits=7):
    """Quantise float → signed INT8 (symmetric, round-to-nearest)."""
    scaled = round(val_float * (1 << frac_bits))
    return max(-128, min(127, int(scaled)))


def to_int16(val_float, frac_bits=7):
    """Quantise float → signed INT16 (symmetric, round-to-nearest)."""
    scaled = round(val_float * (1 << frac_bits))
    return max(-32768, min(32767, int(scaled)))


def hex8(v):
    """INT8 → 2-char hex (two's complement)."""
    return f"{v & 0xFF:02x}"


def hex16(v):
    """INT16 → 4-char hex (two's complement)."""
    return f"{v & 0xFFFF:04x}"


def hex32(v):
    """INT32 → 8-char hex (two's complement)."""
    return f"{v & 0xFFFFFFFF:08x}"


def write_hex_lines(path, values, fmt_fn):
    """Write values to hex file, one per line."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for v in values:
            f.write(fmt_fn(v) + "\n")


# ---------------------------------------------------------------------------
# Layer name mapping: PyTorch state_dict key → (RTL port basename, shape_hint)
# ---------------------------------------------------------------------------
WEIGHT_MAP = {}

# TCN blocks 0-2
for blk in range(3):
    prefix_pt = f"tcn.net.{blk}"
    prefix_rtl = f"b{blk}"
    WEIGHT_MAP[f"{prefix_pt}.conv1.conv.weight"] = (f"{prefix_rtl}_conv1_w", "3d")
    WEIGHT_MAP[f"{prefix_pt}.conv1.conv.bias"] = (f"{prefix_rtl}_conv1_b", "1d")
    WEIGHT_MAP[f"{prefix_pt}.conv2.conv.weight"] = (f"{prefix_rtl}_conv2_w", "3d")
    WEIGHT_MAP[f"{prefix_pt}.conv2.conv.bias"] = (f"{prefix_rtl}_conv2_b", "1d")
    WEIGHT_MAP[f"{prefix_pt}.skip.weight"] = (f"{prefix_rtl}_skip_w", "skip")
    WEIGHT_MAP[f"{prefix_pt}.skip.bias"] = (f"{prefix_rtl}_skip_b", "1d")
    WEIGHT_MAP[f"{prefix_pt}.norm1.weight"] = (f"{prefix_rtl}_n1_g", "1d")
    WEIGHT_MAP[f"{prefix_pt}.norm1.bias"] = (f"{prefix_rtl}_n1_b", "1d")
    WEIGHT_MAP[f"{prefix_pt}.norm2.weight"] = (f"{prefix_rtl}_n2_g", "1d")
    WEIGHT_MAP[f"{prefix_pt}.norm2.bias"] = (f"{prefix_rtl}_n2_b", "1d")

# Trunk (Linear + LayerNorm × 2 stages)
WEIGHT_MAP["trunk.0.weight"] = ("trunk_l1_w", "2d")
WEIGHT_MAP["trunk.0.bias"] = ("trunk_l1_b", "1d")
WEIGHT_MAP["trunk.1.weight"] = ("trunk_ln1_g", "1d")
WEIGHT_MAP["trunk.1.bias"] = ("trunk_ln1_b", "1d")
WEIGHT_MAP["trunk.4.weight"] = ("trunk_l2_w", "2d")
WEIGHT_MAP["trunk.4.bias"] = ("trunk_l2_b", "1d")
WEIGHT_MAP["trunk.5.weight"] = ("trunk_ln2_g", "1d")
WEIGHT_MAP["trunk.5.bias"] = ("trunk_ln2_b", "1d")

# Prediction heads 0-5 (Linear + LayerNorm + Linear)
for h in range(N_HEADS):
    WEIGHT_MAP[f"heads.{h}.0.weight"] = (f"head{h}_l1_w", "2d")
    WEIGHT_MAP[f"heads.{h}.0.bias"] = (f"head{h}_l1_b", "1d")
    WEIGHT_MAP[f"heads.{h}.1.weight"] = (f"head{h}_ln_g", "1d")
    WEIGHT_MAP[f"heads.{h}.1.bias"] = (f"head{h}_ln_b", "1d")
    WEIGHT_MAP[f"heads.{h}.4.weight"] = (f"head{h}_l2_w", "2d")
    WEIGHT_MAP[f"heads.{h}.4.bias"] = (f"head{h}_l2_b", "1d")


# ---------------------------------------------------------------------------
# 1. Export neural weights
# ---------------------------------------------------------------------------
def export_neural_weights(state_dict, out_dir):
    """Read calibrated INT8 hex files and re-export as per-port flat hex files.

    The existing calibrated hex files have layer names like
    weights_tcn_net_0_conv1_conv_weight.hex with one 2-hex-char INT8 per line,
    flattened in row-major (C) order.  We copy them, renaming to RTL port names.
    """
    calib_dir = os.path.join(
        ROOT, "model_weights", "hybrid_v3_noblend", "quantised_int8", "calibrated"
    )
    meta_path = os.path.join(calib_dir, "layer_meta.json")
    meta = json.load(open(meta_path))

    os.makedirs(out_dir, exist_ok=True)
    manifest = {}

    for pt_key, (rtl_name, shape_hint) in WEIGHT_MAP.items():
        # Derive calibrated hex filename: dots → underscores
        calib_key = pt_key.replace(".", "_")
        calib_hex = os.path.join(calib_dir, f"weights_{calib_key}.hex")

        if not os.path.isfile(calib_hex):
            # Blocks 1-2 skip projection: identity (in_ch == out_ch)
            if "skip" in pt_key and torch is not None and pt_key not in state_dict:
                blk = int(pt_key.split(".")[2])
                ch = HIDDEN
                if "weight" in pt_key:
                    values = []
                    for oc in range(ch):
                        for ic in range(ch):
                            values.append(127 if oc == ic else 0)  # identity in Q0.7
                elif "bias" in pt_key:
                    values = [0] * ch
                else:
                    continue
            elif torch is not None and pt_key in state_dict:
                tensor = state_dict[pt_key].detach().cpu().numpy().flatten()
                meta_entry = meta.get(calib_key, {})
                frac = meta_entry.get("frac_bits", 7)
                if isinstance(frac, list):
                    frac = frac[0]
                values = [to_int8(float(v), int(frac)) for v in tensor]
            else:
                print(f"  [WARN] Missing calibrated hex for {pt_key}: {calib_hex}")
                continue
        else:
            # Read existing hex file
            with open(calib_hex) as f:
                lines = [l.strip() for l in f if l.strip()]
            values = []
            for ln in lines:
                v = int(ln, 16)
                if v >= 128:
                    v -= 256
                values.append(v)

        out_path = os.path.join(out_dir, f"{rtl_name}.hex")
        write_hex_lines(out_path, values, hex8)

        # Get shape info
        shape = (
            list(state_dict[pt_key].shape)
            if torch and pt_key in state_dict
            else meta.get(calib_key, {}).get("shape", [len(values)])
        )
        manifest[rtl_name] = {
            "file": f"{rtl_name}.hex",
            "count": len(values),
            "shape": shape,
        }

    # Write manifest
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"  Exported {len(manifest)} weight files to {out_dir}")
    return manifest


# ---------------------------------------------------------------------------
# 2. Export input data
# ---------------------------------------------------------------------------
def export_input_data(data_offset, n_windows, out_dir):
    """Extract windows of power samples from the dataset and export hex files."""
    csv_path = os.path.join(ROOT, "data", "household_clean.csv")
    df = pd.read_csv(csv_path, parse_dates=["Timestamp"])

    os.makedirs(out_dir, exist_ok=True)

    total_samples = n_windows * SEQ_LEN
    start = data_offset
    end = start + total_samples
    chunk = df.iloc[start:end]

    if len(chunk) < total_samples:
        print(f"  [WARN] Only {len(chunk)} samples available (wanted {total_samples})")

    # Raw power (Global_active_power) → INT16 Q8.7
    power = chunk["Global_active_power"].values.astype(float)
    samples_q87 = [to_int16(float(v), THRESH_FRAC) for v in power]
    write_hex_lines(
        os.path.join(out_dir, "samples_int16.hex"),
        samples_q87,
        hex16,
    )

    # Standardized for neural branch → INT8 Q0.7
    mean_p = power.mean()
    std_p = power.std() + 1e-8
    x_std = (power - mean_p) / std_p
    x_nn = [to_int8(float(v), 7) for v in x_std]
    write_hex_lines(
        os.path.join(out_dir, "samples_nn_int8.hex"),
        x_nn,
        hex8,
    )

    # Timestamps
    ts = chunk["Timestamp"]
    ts_lines = []
    for t in ts:
        # Pack: hour(5) | minute(6) | dow(3) | month(4) = 18 bits → 5 hex chars
        h = t.hour
        m = t.minute
        dow = t.dayofweek
        mon = t.month - 1  # 0-based
        packed = (h << 13) | (m << 7) | (dow << 4) | mon
        ts_lines.append(f"{packed:05x}")
    with open(os.path.join(out_dir, "timestamps.hex"), "w") as f:
        for ln in ts_lines:
            f.write(ln + "\n")

    # Also save scaler params for reference
    info = {
        "data_offset": data_offset,
        "n_windows": n_windows,
        "n_samples": len(chunk),
        "power_mean": float(mean_p),
        "power_std": float(std_p),
    }
    with open(os.path.join(out_dir, "data_info.json"), "w") as f:
        json.dump(info, f, indent=2)

    print(f"  Exported {len(chunk)} input samples to {out_dir}")


# ---------------------------------------------------------------------------
# 3. Golden tree traversal
# ---------------------------------------------------------------------------
def traverse_tree_quantised(nodes_packed, base, features_int16):
    """Walk a single tree using INT16 features and packed 64-bit nodes.

    Returns the leaf value (INT16 Q2.13).
    """
    idx = 0
    while True:
        word = nodes_packed[base + idx]
        is_leaf = (word >> 63) & 1
        feat_idx = (word >> 56) & 0x7F
        thresh_raw = (word >> 40) & 0xFFFF
        left = (word >> 33) & 0x7F
        right = (word >> 26) & 0x7F
        leaf_raw = (word >> 10) & 0xFFFF

        if is_leaf:
            # Sign-extend 16-bit
            if leaf_raw >= 0x8000:
                return leaf_raw - 0x10000
            return leaf_raw

        # Sign-extend threshold
        thresh = thresh_raw if thresh_raw < 0x8000 else thresh_raw - 0x10000
        # Sign-extend feature
        fval = features_int16[feat_idx]
        if isinstance(fval, int) and fval >= 0x8000:
            fval = fval - 0x10000

        if fval <= thresh:
            idx = left
        else:
            idx = right


def compute_golden_tree_predictions(features_int16, out_dir):
    """For each horizon, load tree hex files and compute expected prediction.

    features_int16: list of 106 signed INT16 values (the combined feature vector).
    """
    mem_dir = os.path.join(ROOT, "rtl", "trees", "mem")
    os.makedirs(out_dir, exist_ok=True)
    predictions = []

    for h in range(6):
        # Read tree nodes
        with open(os.path.join(mem_dir, f"trees_h{h}.hex")) as f:
            nodes = [int(l.strip(), 16) for l in f if l.strip()]

        # Read offsets
        with open(os.path.join(mem_dir, f"offsets_h{h}.hex")) as f:
            offsets = [int(l.strip(), 16) for l in f if l.strip()]

        # Read metadata
        with open(os.path.join(mem_dir, f"meta_h{h}.txt")) as f:
            meta_lines = [l.strip() for l in f]
        n_trees = int(meta_lines[0])
        baseline_hex = int(meta_lines[1], 16)
        # Sign-extend baseline from 16-bit to 32-bit
        baseline = baseline_hex if baseline_hex < 0x8000 else baseline_hex - 0x10000

        # Traverse all trees and accumulate
        acc = baseline
        for t in range(n_trees):
            leaf = traverse_tree_quantised(nodes, offsets[t], features_int16)
            acc += leaf

        predictions.append(acc)
        print(
            f"  h{h}: n_trees={n_trees}, baseline={baseline}, prediction={acc} (0x{acc & 0xFFFFFFFF:08x})"
        )

    write_hex_lines(
        os.path.join(out_dir, "tree_predictions.hex"),
        predictions,
        hex32,
    )
    return predictions


# ---------------------------------------------------------------------------
# 4. Generate synthetic feature vector for tree golden comparison
# ---------------------------------------------------------------------------
def generate_synthetic_features(out_dir):
    """Create a known 106-element INT16 feature vector for golden comparison.

    Uses small deterministic values so we can trace tree decisions.
    """
    os.makedirs(out_dir, exist_ok=True)
    features = []
    for i in range(N_FEATS_TREE):
        # Small deterministic values: features[i] = (i * 17 - 500) clamped to INT16
        v = i * 17 - 500
        v = max(-32768, min(32767, v))
        features.append(v)

    write_hex_lines(
        os.path.join(out_dir, "golden_features_106.hex"),
        features,
        hex16,
    )

    # Compute tree predictions for these features
    print("\n  Golden tree predictions for synthetic features:")
    preds = compute_golden_tree_predictions(features, out_dir)
    return features, preds


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 6: INT8 Quantized Inference Engine (matches RTL exactly)
# ═══════════════════════════════════════════════════════════════════════════════


def sat8(v):
    """Saturate to signed INT8 [-128, 127]."""
    if v > 127:
        return 127
    elif v < -128:
        return -128
    return int(v)


def asr(v, bits):
    """Arithmetic right shift (matches SystemVerilog >>>)."""
    if v >= 0:
        return v >> bits
    else:
        return (
            -((-v) >> bits)
            if ((-v) >> bits) << bits == -v
            else -((-v + (1 << bits) - 1) >> bits)
        )


def asr_int(v, bits):
    """Arithmetic right shift matching Verilog >>> semantics exactly.
    For negative values: floor division toward negative infinity."""
    return v >> bits  # Python >> on int is arithmetic shift


def gelu_lut_fn(x):
    """GELU LUT matching RTL tcn_block / trunk / prediction_heads.

    4-segment PWL: sv <= -96 → 0, -96<sv<=-32 → ((sv+96)*3)>>>4,
    -32<sv<=0 → sv>>>1, sv>0 → sv.
    """
    sv = x  # already signed int in [-128, 127]
    if sv <= -96:
        return 0
    elif sv <= -32:
        return sat8(((sv + 96) * 3) >> 4)
    elif sv <= 0:
        return sat8(sv >> 1)  # Python >> is arithmetic for negative
    else:
        return sat8(sv)


def isqrt_approx(var_val):
    """Inverse sqrt LUT matching RTL trunk/heads isqrt_approx function."""
    if var_val <= 0:
        return 127
    elif var_val <= 1:
        return 127
    elif var_val <= 4:
        return 64
    elif var_val <= 9:
        return 42
    elif var_val <= 16:
        return 32
    elif var_val <= 25:
        return 25
    elif var_val <= 36:
        return 21
    elif var_val <= 49:
        return 18
    elif var_val <= 64:
        return 16
    elif var_val <= 100:
        return 12
    elif var_val <= 256:
        return 8
    elif var_val <= 1024:
        return 4
    else:
        return 2


def layer_norm_vec(x_vec, gamma, beta):
    """Fixed-point LayerNorm matching RTL trunk/heads combinational LN.

    mean = sum / vec_len (integer division)
    c[i] = x[i] - mean
    var = sum(c^2) / vec_len
    isqrt = LUT(var)
    norm = (c * isqrt) >> 7
    scaled = (norm * gamma) >> 7 + beta
    -> sat8
    """
    vec_len = len(x_vec)
    sum_val = sum(int(x) for x in x_vec)
    mean_val = sum_val // vec_len  # Python // truncates toward -inf like Verilog

    c_vals = [int(x) - mean_val for x in x_vec]
    var_sum = sum(c * c for c in c_vals)
    var_val = var_sum // vec_len
    isqrt_val = isqrt_approx(var_val)

    out = []
    for i in range(vec_len):
        c = int(x_vec[i]) - mean_val
        norm = (c * isqrt_val) >> 7
        scaled = ((norm * int(gamma[i])) >> 7) + int(beta[i])
        out.append(sat8(scaled))
    return out


def linear_layer(x_in, weight, bias, frac_bits=7):
    """Fully-connected layer matching RTL linear_layer.sv.

    y[oc] = sat8((sum_ic(w[oc][ic]*x[ic]) + b[oc]) >> frac_bits)
    """
    out_dim = len(weight)
    in_dim = len(weight[0])
    out = []
    for oc in range(out_dim):
        acc = int(bias[oc])
        for ic in range(in_dim):
            acc += int(weight[oc][ic]) * int(x_in[ic])
        shifted = acc >> frac_bits
        out.append(sat8(shifted))
    return out


def causal_conv1d(x_stream, weight, bias, in_ch, out_ch, k, dil, frac_bits=7):
    """Streaming causal conv1d matching RTL causal_conv1d.sv.

    x_stream: list of timesteps, each a list of in_ch INT8 values
    weight: [out_ch][in_ch][k]
    Returns: list of timesteps, each out_ch INT8 values
    """
    sr_depth = (k - 1) * dil
    # Shift registers per channel, initialized to 0
    sr = [[0] * sr_depth for _ in range(in_ch)]
    results = []

    for t_step in x_stream:
        # Extract taps: tap[ch][ki] = sample at delay ki*dil
        taps = []
        for ch in range(in_ch):
            ch_taps = [t_step[ch]]  # tap[0] = current input
            for ki in range(1, k):
                ch_taps.append(sr[ch][ki * dil - 1])
            taps.append(ch_taps)

        # MAC for each output channel
        y_step = []
        for oc in range(out_ch):
            acc = int(bias[oc])
            for ic in range(in_ch):
                for ki in range(k):
                    acc += int(weight[oc][ic][ki]) * int(taps[ic][ki])
            shifted = acc >> frac_bits
            y_step.append(sat8(shifted))
        results.append(y_step)

        # Update shift registers
        for ch in range(in_ch):
            for d in range(sr_depth - 1, 0, -1):
                sr[ch][d] = sr[ch][d - 1]
            if sr_depth > 0:
                sr[ch][0] = t_step[ch]

    return results


def input_augment(x_samples):
    """Input augmentation: x → [x, Δ, Δ²] matching RTL input_augment.sv."""
    results = []
    x_prev = 0
    d1_prev = 0
    first = True

    for x in x_samples:
        x_val = int(x)
        if first:
            d1 = 0
            d2 = 0
            d1_prev = 0
            first = False
        else:
            d1_raw = x_val - x_prev
            d1 = sat8(d1_raw)
            d2_raw = d1_raw - d1_prev
            d2 = sat8(d2_raw)
            d1_prev = d1
        results.append([x_val, d1, d2])
        x_prev = x_val
    return results


def tcn_block(
    x_stream,
    conv1_w,
    conv1_b,
    conv2_w,
    conv2_b,
    skip_w,
    skip_b,
    n1_g,
    n1_b,
    n2_g,
    n2_b,
    in_ch,
    out_ch,
    k,
    dil,
    frac_bits1=7,
    frac_bits2=7,
    frac_skip=7,
):
    """One TCN residual block matching RTL tcn_block.sv.

    conv1 → LN → GELU → conv2 → LN → GELU + skip(x) → output
    """
    seq_len = len(x_stream)

    # Conv1: CausalConv1d(in_ch → out_ch)
    conv1_out = causal_conv1d(
        x_stream, conv1_w, conv1_b, in_ch, out_ch, k, dil, frac_bits1
    )

    # LN1 + GELU1  (applied per timestep)
    gelu1_out = []
    for t in range(seq_len):
        ln_out = layer_norm_vec(conv1_out[t], n1_g, n1_b)
        gelu_out = [gelu_lut_fn(v) for v in ln_out]
        gelu1_out.append(gelu_out)

    # Conv2: CausalConv1d(out_ch → out_ch)
    conv2_out = causal_conv1d(
        gelu1_out, conv2_w, conv2_b, out_ch, out_ch, k, dil, frac_bits2
    )

    # LN2 + GELU2
    gelu2_out = []
    for t in range(seq_len):
        ln_out = layer_norm_vec(conv2_out[t], n2_g, n2_b)
        gelu_out = [gelu_lut_fn(v) for v in ln_out]
        gelu2_out.append(gelu_out)

    # Skip connection:
    # RTL delays x_in by 2 cycles (skip_d0, skip_d1).
    # skip_d1 at time t corresponds to x_in at time t-2.
    # For t<2, skip_d1 = 0 (reset value).
    skip_delayed = (
        [[0] * in_ch, [0] * in_ch] + x_stream[:-2]
        if seq_len > 2
        else [[0] * in_ch] * seq_len
    )

    # Residual add: output = gelu2 + skip_proj(x_delayed)
    results = []
    for t in range(seq_len):
        skip_val = skip_delayed[t]
        if in_ch == out_ch:
            # Identity skip
            skip_proj = list(skip_val)
        else:
            # 1x1 conv projection
            skip_proj = []
            for oc in range(out_ch):
                acc = int(skip_b[oc])
                for ic in range(in_ch):
                    acc += int(skip_w[oc][ic]) * int(skip_val[ic])
                acc = acc >> frac_skip
                skip_proj.append(sat8(acc))

        out_t = []
        for ch in range(out_ch):
            sum_r = int(gelu2_out[t][ch]) + int(skip_proj[ch])
            out_t.append(sat8(sum_r))
        results.append(out_t)

    return results


def multiscale_pool(ts_buf, ch=HIDDEN, seq_len=SEQ_LEN):
    """Multi-scale pooling matching RTL multiscale_pool.sv.

    global_mean(ch) + last5_flat(ch*5) + mean10(ch) + mean20(ch) = ch*8 = 128
    """
    assert len(ts_buf) == seq_len

    pool = []

    # 1. Global mean
    for c in range(ch):
        s = sum(int(ts_buf[t][c]) for t in range(seq_len))
        pool.append(sat8(s // seq_len))

    # 2. Last 5 timesteps, flattened
    for t in range(seq_len - 5, seq_len):
        for c in range(ch):
            pool.append(int(ts_buf[t][c]))

    # 3. Mean of last 10
    for c in range(ch):
        s = sum(int(ts_buf[t][c]) for t in range(seq_len - 10, seq_len))
        pool.append(sat8(s // 10))

    # 4. Mean of last 20
    for c in range(ch):
        s = sum(int(ts_buf[t][c]) for t in range(seq_len - 20, seq_len))
        pool.append(sat8(s // 20))

    return pool  # length = ch * 8 = 128


def load_weights_from_hex(nn_weights_dir):
    """Load all INT8 weight hex files into a dict keyed by RTL port name."""
    manifest_path = os.path.join(nn_weights_dir, "manifest.json")
    with open(manifest_path) as f:
        manifest = json.load(f)

    weights = {}
    for rtl_name, info in manifest.items():
        hex_path = os.path.join(nn_weights_dir, info["file"])
        with open(hex_path) as f:
            lines = [l.strip() for l in f if l.strip()]
        vals = []
        for ln in lines:
            v = int(ln, 16)
            if v >= 128:
                v -= 256
            vals.append(v)
        weights[rtl_name] = {
            "values": vals,
            "shape": info["shape"],
            "count": info["count"],
        }
    return weights


def reshape_weight(w_entry, shape):
    """Reshape flat weight values to the given shape (nested lists)."""
    vals = w_entry["values"]
    if len(shape) == 1:
        return vals
    elif len(shape) == 2:
        rows, cols = shape
        return [vals[r * cols : (r + 1) * cols] for r in range(rows)]
    elif len(shape) == 3:
        d0, d1, d2 = shape
        result = []
        for i in range(d0):
            layer = []
            for j in range(d1):
                start = i * d1 * d2 + j * d2
                layer.append(vals[start : start + d2])
            result.append(layer)
        return result
    return vals


def compute_golden_neural(nn_weights_dir, x_nn_samples, aug_feats_int8, out_dir):
    """Run full INT8 quantized neural inference matching RTL exactly.

    Args:
        nn_weights_dir: path to tb/golden/nn_weights/
        x_nn_samples: list of SEQ_LEN INT8 samples (standardized power)
        aug_feats_int8: list of N_AUG=42 INT8 augmented features
        out_dir: output directory for golden hex files

    Returns:
        (repr_64, preds_6, layer_activations)
    """
    os.makedirs(out_dir, exist_ok=True)
    weights = load_weights_from_hex(nn_weights_dir)

    def w(name):
        return reshape_weight(weights[name], weights[name]["shape"])

    def w1d(name):
        return weights[name]["values"]

    print("    Loading weights...")
    # TCN block weights
    blk_weights = []
    for b in range(3):
        bp = f"b{b}"
        in_c = 3 if b == 0 else HIDDEN
        bw = {
            "conv1_w": reshape_weight(
                weights[f"{bp}_conv1_w"], weights[f"{bp}_conv1_w"]["shape"]
            ),
            "conv1_b": w1d(f"{bp}_conv1_b"),
            "conv2_w": reshape_weight(
                weights[f"{bp}_conv2_w"], weights[f"{bp}_conv2_w"]["shape"]
            ),
            "conv2_b": w1d(f"{bp}_conv2_b"),
            "skip_w": reshape_weight(
                weights[f"{bp}_skip_w"], weights[f"{bp}_skip_w"]["shape"][:2]
            ),
            "skip_b": w1d(f"{bp}_skip_b"),
            "n1_g": w1d(f"{bp}_n1_g"),
            "n1_b": w1d(f"{bp}_n1_b"),
            "n2_g": w1d(f"{bp}_n2_g"),
            "n2_b": w1d(f"{bp}_n2_b"),
            "in_ch": in_c,
        }
        blk_weights.append(bw)

    # Trunk weights
    trunk_w = {
        "l1_w": w("trunk_l1_w"),
        "l1_b": w1d("trunk_l1_b"),
        "ln1_g": w1d("trunk_ln1_g"),
        "ln1_b": w1d("trunk_ln1_b"),
        "l2_w": w("trunk_l2_w"),
        "l2_b": w1d("trunk_l2_b"),
        "ln2_g": w1d("trunk_ln2_g"),
        "ln2_b": w1d("trunk_ln2_b"),
    }

    # Head weights
    head_w = []
    for h in range(N_HEADS):
        hw = {
            "l1_w": w(f"head{h}_l1_w"),
            "l1_b": w1d(f"head{h}_l1_b"),
            "ln_g": w1d(f"head{h}_ln_g"),
            "ln_b": w1d(f"head{h}_ln_b"),
            "l2_w": w(f"head{h}_l2_w"),
            "l2_b": w1d(f"head{h}_l2_b"),
        }
        head_w.append(hw)

    activations = {}
    # Per-layer fixed-point shifts (must mirror RTL module parameters).
    frac_cfg = {
        "b0": {"conv1": 4, "conv2": 6, "skip": 4},
        "b1": {"conv1": 5, "conv2": 6, "skip": 5},
        "b2": {"conv1": 5, "conv2": 6, "skip": 5},
        "trunk": {"l1": 4, "l2": 6},
        "heads": {"l1": 5, "l2": 7},
    }

    # ── Stage 1: Input augmentation ───────────────────────────────────────
    print("    Stage 1: Input augmentation...")
    aug_stream = input_augment(x_nn_samples)
    activations["input_augment"] = aug_stream
    last_x = aug_stream[-1][0]
    last_d1 = aug_stream[-1][1]

    # ── Stage 2: TCN Backbone (3 blocks) ──────────────────────────────────
    print("    Stage 2: TCN backbone...")
    stream = aug_stream
    dilations = [1, 2, 4]
    for b in range(3):
        bw = blk_weights[b]
        in_c = bw["in_ch"]
        stream = tcn_block(
            stream,
            bw["conv1_w"],
            bw["conv1_b"],
            bw["conv2_w"],
            bw["conv2_b"],
            bw["skip_w"],
            bw["skip_b"],
            bw["n1_g"],
            bw["n1_b"],
            bw["n2_g"],
            bw["n2_b"],
            in_c,
            HIDDEN,
            K,
            dilations[b],
            frac_cfg[f"b{b}"]["conv1"],
            frac_cfg[f"b{b}"]["conv2"],
            frac_cfg[f"b{b}"]["skip"],
        )
        activations[f"block{b}_out"] = stream
        print(f"      Block {b} done, sample[49][0:3] = {stream[49][:3]}")

    # ── Stage 3: Multi-scale pooling ──────────────────────────────────────
    print("    Stage 3: Multi-scale pooling...")
    pool = multiscale_pool(stream, HIDDEN, SEQ_LEN)
    activations["pool"] = pool
    print(f"      Pool[0:4] = {pool[:4]}")

    # ── Stage 4: Fusion ───────────────────────────────────────────────────
    print("    Stage 4: Fusion...")
    fused = pool + [last_x, last_d1] + list(aug_feats_int8)
    assert len(fused) == FNN_IN, f"Fused length {len(fused)} != {FNN_IN}"
    activations["fused"] = fused

    # ── Stage 5: Trunk ────────────────────────────────────────────────────
    print("    Stage 5: Trunk...")
    # Linear 1
    lin1_out = linear_layer(
        fused, trunk_w["l1_w"], trunk_w["l1_b"], frac_cfg["trunk"]["l1"]
    )
    activations["trunk_lin1"] = lin1_out
    # LN1 + GELU
    ln1_out = layer_norm_vec(lin1_out, trunk_w["ln1_g"], trunk_w["ln1_b"])
    act1 = [gelu_lut_fn(v) for v in ln1_out]
    activations["trunk_act1"] = act1
    # Linear 2
    lin2_out = linear_layer(
        act1, trunk_w["l2_w"], trunk_w["l2_b"], frac_cfg["trunk"]["l2"]
    )
    activations["trunk_lin2"] = lin2_out
    # LN2 + GELU → repr
    ln2_out = layer_norm_vec(lin2_out, trunk_w["ln2_g"], trunk_w["ln2_b"])
    repr_out = [gelu_lut_fn(v) for v in ln2_out]
    activations["repr"] = repr_out
    print(f"      repr[0:4] = {repr_out[:4]}")

    # ── Stage 6: Prediction heads ─────────────────────────────────────────
    print("    Stage 6: Prediction heads...")
    preds = []
    for h in range(N_HEADS):
        hw = head_w[h]
        # Linear 1
        h_lin1 = linear_layer(repr_out, hw["l1_w"], hw["l1_b"], frac_cfg["heads"]["l1"])
        # LN + GELU
        h_ln = layer_norm_vec(h_lin1, hw["ln_g"], hw["ln_b"])
        h_act = [gelu_lut_fn(v) for v in h_ln]
        # Linear 2 (outputs 1 value)
        h_lin2 = linear_layer(h_act, hw["l2_w"], hw["l2_b"], frac_cfg["heads"]["l2"])
        preds.append(h_lin2[0])
        activations[f"head{h}_lin1"] = h_lin1
        print(f"      Head {h}: pred = {h_lin2[0]}")

    # ── Write golden hex files ────────────────────────────────────────────
    write_hex_lines(os.path.join(out_dir, "golden_repr_64.hex"), repr_out, hex8)
    write_hex_lines(os.path.join(out_dir, "golden_preds_6.hex"), preds, hex8)
    write_hex_lines(os.path.join(out_dir, "golden_fused_172.hex"), fused, hex8)

    # Write per-layer activations for debugging
    act_dir = os.path.join(out_dir, "activations")
    os.makedirs(act_dir, exist_ok=True)
    for name, data in activations.items():
        if isinstance(data[0], list):
            # Time-series data: flatten
            flat = [v for t in data for v in t]
        else:
            flat = data
        write_hex_lines(os.path.join(act_dir, f"{name}.hex"), flat, hex8)

    # Write input data used
    write_hex_lines(os.path.join(out_dir, "golden_x_nn_50.hex"), x_nn_samples, hex8)
    write_hex_lines(
        os.path.join(out_dir, "golden_aug_feats_42.hex"), list(aug_feats_int8), hex8
    )

    print(f"    Golden neural outputs written to {out_dir}")
    return repr_out, preds, activations


def compute_golden_full_system(nn_weights_dir, x_nn_samples, aug_feats_int8, out_dir):
    """Run golden neural inference then tree evaluation with real repr features.

    Produces golden data for the full end-to-end system test.
    """
    os.makedirs(out_dir, exist_ok=True)

    # 1. Neural inference
    repr_out, preds, _ = compute_golden_neural(
        nn_weights_dir, x_nn_samples, aug_feats_int8, out_dir
    )

    # 2. Build tree feature vector: aug_features[42] (INT16) + repr[64] (INT8→INT16)
    # For the tree features, we use synthetic aug_features (same as Phase 5)
    # since aug_feature_top output depends on the full streaming history.
    # The repr features are sign-extended from INT8 to INT16.
    features = []
    # Aug features: use small deterministic values (matching generate_synthetic_features)
    for i in range(N_AUG):
        v = i * 17 - 500
        v = max(-32768, min(32767, v))
        features.append(v)
    # Repr features: sign-extend INT8 → INT16
    for r in repr_out:
        features.append(r)  # Already signed, [-128, 127] fits in INT16
    assert len(features) == N_FEATS_TREE

    # 3. Tree evaluation
    print("\n  Golden tree predictions with real repr features:")
    tree_preds = compute_golden_tree_predictions(features, out_dir)

    # Write combined features
    write_hex_lines(
        os.path.join(out_dir, "golden_tree_features_106.hex"), features, hex16
    )

    return repr_out, preds, tree_preds


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Generate golden reference files")
    parser.add_argument(
        "--data-offset",
        type=int,
        default=2000,
        help="Starting row in household_clean.csv",
    )
    parser.add_argument(
        "--n-windows", type=int, default=2, help="Number of 50-sample windows to export"
    )
    args = parser.parse_args()

    golden_dir = os.path.join(ROOT, "tb", "golden")

    print("=" * 60)
    print("  Golden Reference Generator — Phase 6")
    print("=" * 60)

    # --- Neural weights ---
    print("\n[1/5] Exporting neural weights...")
    if torch is not None:
        with open(
            os.path.join(ROOT, "model_weights", "hybrid_v3_noblend", "hybrid.pkl"), "rb"
        ) as f:
            model = CPUUnpickler(f).load()
        sd = model["tcn_state_dict"]
    else:
        sd = {}
    nn_weights_dir = os.path.join(golden_dir, "nn_weights")
    export_neural_weights(sd, nn_weights_dir)

    # --- Input data ---
    print("\n[2/5] Exporting input data...")
    input_dir = os.path.join(golden_dir, "input_data")
    export_input_data(args.data_offset, args.n_windows, input_dir)

    # --- Tree golden predictions (synthetic features) ---
    print("\n[3/5] Computing golden tree predictions (synthetic features)...")
    generate_synthetic_features(os.path.join(golden_dir, "expected"))

    # --- Phase 6: Neural golden inference ---
    print("\n[4/5] Running INT8 quantized neural inference...")
    # Load the first window of NN input samples
    nn_hex = os.path.join(input_dir, "samples_nn_int8.hex")
    with open(nn_hex) as f:
        all_nn = [int(l.strip(), 16) for l in f if l.strip()]
    # Sign-extend
    all_nn = [v - 256 if v >= 128 else v for v in all_nn]
    x_nn_win1 = all_nn[:SEQ_LEN]

    # Augmented features: use simple deterministic INT8 values
    # (In the real system, PS computes these; for golden test we use known values)
    aug_feats = [sat8((i * 7 - 100)) for i in range(N_AUG)]

    expected_dir = os.path.join(golden_dir, "expected")
    repr_out, preds, _ = compute_golden_neural(
        nn_weights_dir, x_nn_win1, aug_feats, expected_dir
    )

    print(f"\n  Neural predictions: {preds}")
    print(f"  Repr[0:8]: {repr_out[:8]}")

    # --- Phase 6: Full system golden (neural + tree) ---
    print("\n[5/5] Computing full-system golden (neural → tree)...")
    compute_golden_full_system(nn_weights_dir, x_nn_win1, aug_feats, expected_dir)

    print("\n" + "=" * 60)
    print("  Done. Files written to tb/golden/")
    print("=" * 60)


if __name__ == "__main__":
    main()
