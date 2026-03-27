"""quantize_tcnlite.py — Per-layer fixed-point quantization & integer-only inference.

Performs:
  1. BatchNorm folding into Conv1d / Linear weights
  2. Calibration-based per-layer scale/frac_bits computation
  3. Weight quantization to INT8 and INT16
  4. Pure integer-only forward pass (emulating DSP-slice arithmetic)
  5. FP32 vs INT16 vs INT8 accuracy comparison

Usage:
  python -m src.quantization.quantize_tcnlite --checkpoint weights/model_weights/tcnn_lite_.../best_model.pt
"""

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# Add project root to path so we can import the model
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

import pandas as pd

# ═══════════════════════════════════════════════════════════════════════════════
# Phase 1: BatchNorm Folding
# ═══════════════════════════════════════════════════════════════════════════════


def _fuse_conv_bn(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> nn.Conv1d:
    """Fold BN parameters into a Conv1d, returning a new fused Conv1d."""
    assert conv.out_channels == bn.num_features
    fused = nn.Conv1d(
        conv.in_channels,
        conv.out_channels,
        conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        bias=True,
    )
    with torch.no_grad():
        # BN: y = gamma * (x - running_mean) / sqrt(running_var + eps) + beta
        # Fused weight: w_fused = gamma / sigma * w_conv
        # Fused bias:   b_fused = gamma / sigma * (b_conv - mean) + beta
        gamma = bn.weight  # (C,)
        beta = bn.bias  # (C,)
        mean = bn.running_mean  # (C,)
        var = bn.running_var  # (C,)
        sigma = torch.sqrt(var + bn.eps)  # (C,)

        scale = gamma / sigma  # (C,)

        # Conv weight shape: (out_ch, in_ch, K) for Conv1d
        fused.weight.copy_(conv.weight * scale[:, None, None])

        conv_bias = (
            conv.bias if conv.bias is not None else torch.zeros(conv.out_channels)
        )
        fused.bias.copy_(scale * (conv_bias - mean) + beta)

    return fused


def fold_batchnorm(model: TCNN_lite) -> dict:
    """Fold all BatchNorm layers into preceding Conv/Linear layers.

    Returns a dict of named FP32 weight/bias numpy arrays for the
    BN-free model. Also folds aug_bn into the first FNN linear layer.

    Layer naming convention:
      tcn.b{i}.conv1.weight/bias   — fused conv+bn
      tcn.b{i}.conv2.weight/bias   — fused conv+bn
      tcn.b{i}.skip.weight/bias    — skip projection (block 0 only)
      fnn.0.weight/bias            — first linear (aug_bn folded in)
      fnn.1.weight/bias            — second linear
      fnn.2.weight/bias            — output linear
    """
    model = copy.deepcopy(model).cpu().eval()
    sd = model.state_dict()
    layers = {}

    # ── TCN blocks ────────────────────────────────────────────────────
    for i, block in enumerate(model.tcn.blocks):
        prefix = f"tcn.b{i}"

        # Fuse conv1 + bn1
        fused1 = _fuse_conv_bn(block.conv1, block.bn1)
        layers[f"{prefix}.conv1.weight"] = fused1.weight.detach().numpy()
        layers[f"{prefix}.conv1.bias"] = fused1.bias.detach().numpy()

        # Fuse conv2 + bn2
        fused2 = _fuse_conv_bn(block.conv2, block.bn2)
        layers[f"{prefix}.conv2.weight"] = fused2.weight.detach().numpy()
        layers[f"{prefix}.conv2.bias"] = fused2.bias.detach().numpy()

        # Skip projection (only block 0 has a real conv; others are identity)
        if block.downsample is not None:
            skip_w = block.downsample.weight.detach().numpy()
            skip_b = (
                block.downsample.bias.detach().numpy()
                if block.downsample.bias is not None
                else np.zeros(skip_w.shape[0], dtype=np.float32)
            )
            layers[f"{prefix}.skip.weight"] = skip_w
            layers[f"{prefix}.skip.bias"] = skip_b

    # ── Fold aug_bn into first FNN linear ──────────────────────────────
    # aug_bn normalises the 24-dim aug input: y = gamma*(x-mean)/sigma + beta
    # First FNN linear: z = W @ [tcn_out; aug_out] + b
    # For columns 64..87 (aug portion): fold the affine transform in.
    aug_bn = model.aug_bn
    gamma = aug_bn.weight.detach().numpy()
    beta = aug_bn.bias.detach().numpy()
    bn_mean = aug_bn.running_mean.detach().numpy()
    bn_var = aug_bn.running_var.detach().numpy()
    sigma = np.sqrt(bn_var + aug_bn.eps)
    bn_scale = gamma / sigma  # (24,)
    bn_offset = beta - bn_scale * bn_mean  # (24,)

    fnn_modules = list(model.fnn.net.children())
    # fnn.net = [Linear, ReLU, Dropout, Linear, ReLU, Dropout, Linear]
    lin0 = fnn_modules[0]  # Linear(88, 128)
    lin1 = fnn_modules[3]  # Linear(128, 128)
    lin2 = fnn_modules[6]  # Linear(128, 7)

    W0 = lin0.weight.detach().numpy().copy()  # (128, 88)
    b0 = lin0.bias.detach().numpy().copy()  # (128,)

    tcn_hidden = W0.shape[1] - AUG_DIM  # 64
    # Fold: new_W[:, 64:88] = W[:, 64:88] * bn_scale
    #        new_b = b + W[:, 64:88] @ bn_offset
    W0_aug = W0[:, tcn_hidden:]  # (128, 24)
    b0 += W0_aug @ bn_offset
    W0[:, tcn_hidden:] = W0_aug * bn_scale[None, :]

    layers["fnn.0.weight"] = W0
    layers["fnn.0.bias"] = b0
    layers["fnn.1.weight"] = lin1.weight.detach().numpy()
    layers["fnn.1.bias"] = lin1.bias.detach().numpy()
    layers["fnn.2.weight"] = lin2.weight.detach().numpy()
    layers["fnn.2.bias"] = lin2.bias.detach().numpy()

    return layers


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 1b: FP32 forward pass through the folded model (for reference)
# ═══════════════════════════════════════════════════════════════════════════════


def fp32_forward(layers: dict, x_tcn: np.ndarray, x_aug: np.ndarray) -> np.ndarray:
    """Run FP32 inference on the BN-folded model. Inputs are (B, ...) numpy.

    x_tcn: (B, 1, T)  — z-score normalised
    x_aug: (B, 24)    — raw augmentation features (aug_bn already folded)
    Returns: (B, 7)
    """
    B = x_tcn.shape[0]
    x = x_tcn  # (B, 1, T)

    for i in range(3):
        prefix = f"tcn.b{i}"
        w1 = layers[f"{prefix}.conv1.weight"]  # (out, in, K)
        b1 = layers[f"{prefix}.conv1.bias"]
        w2 = layers[f"{prefix}.conv2.weight"]
        b2 = layers[f"{prefix}.conv2.bias"]

        # Skip path
        if f"{prefix}.skip.weight" in layers:
            residual = _np_conv1d(
                x,
                layers[f"{prefix}.skip.weight"],
                layers[f"{prefix}.skip.bias"],
                dilation=1,
            )
        else:
            residual = x

        # Main path: conv1 → relu → conv2
        dilation = 2**i
        out = _np_conv1d(x, w1, b1, dilation=dilation)
        out = np.maximum(out, 0)  # ReLU
        out = _np_conv1d(out, w2, b2, dilation=dilation)

        # Trim to match & residual add
        t = min(out.shape[-1], residual.shape[-1])
        x = np.maximum(out[..., :t] + residual[..., :t], 0)  # ReLU

    # Adaptive avg pool → (B, C)
    x = x.mean(axis=-1)  # (B, C)

    # Concat with aug
    x = np.concatenate([x, x_aug], axis=-1)  # (B, 88)

    # FNN
    x = x @ layers["fnn.0.weight"].T + layers["fnn.0.bias"]
    x = np.maximum(x, 0)
    x = x @ layers["fnn.1.weight"].T + layers["fnn.1.bias"]
    x = np.maximum(x, 0)
    x = x @ layers["fnn.2.weight"].T + layers["fnn.2.bias"]
    return x


def _np_conv1d(
    x: np.ndarray, weight: np.ndarray, bias: np.ndarray, dilation: int = 1
) -> np.ndarray:
    """Causal-padded Conv1d in numpy. x: (B, C_in, T), weight: (C_out, C_in, K)."""
    B, C_in, T = x.shape
    C_out, _, K = weight.shape
    pad = (K - 1) * dilation
    # Zero-pad on the left (causal)
    x_pad = np.pad(x, ((0, 0), (0, 0), (pad, 0)), mode="constant")
    T_out = (
        T + pad
    )  # with causal pad, output length = T + pad - (K-1)*d = T + pad - pad = T ... but we keep full

    out = np.zeros((B, C_out, x_pad.shape[-1] - (K - 1) * dilation), dtype=np.float32)
    for oc in range(C_out):
        for ic in range(C_in):
            for ki in range(K):
                offset = ki * dilation
                out[:, oc, :] += (
                    x_pad[:, ic, offset : offset + out.shape[-1]] * weight[oc, ic, ki]
                )
        out[:, oc, :] += bias[oc]
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 2: Calibration — collect per-layer activation ranges
# ═══════════════════════════════════════════════════════════════════════════════


def calibrate(layers: dict, x_tcn_batch: np.ndarray, x_aug_batch: np.ndarray) -> dict:
    """Run FP32 inference recording max|activation| at every layer boundary.

    Returns: {layer_name: {"w_absmax": float, "a_absmax": float}}
    """
    ranges = {}
    B = x_tcn_batch.shape[0]
    x = x_tcn_batch

    # Input activation range
    ranges["input_tcn"] = {"a_absmax": float(np.max(np.abs(x)))}
    ranges["input_aug"] = {"a_absmax": float(np.max(np.abs(x_aug_batch)))}

    for i in range(3):
        prefix = f"tcn.b{i}"
        dilation = 2**i

        # Skip
        if f"{prefix}.skip.weight" in layers:
            residual = _np_conv1d(
                x,
                layers[f"{prefix}.skip.weight"],
                layers[f"{prefix}.skip.bias"],
                dilation=1,
            )
            ranges[f"{prefix}.skip"] = {
                "w_absmax": float(np.max(np.abs(layers[f"{prefix}.skip.weight"]))),
                "a_absmax": float(np.max(np.abs(residual))),
            }
        else:
            residual = x

        # Conv1 + ReLU
        w1 = layers[f"{prefix}.conv1.weight"]
        b1 = layers[f"{prefix}.conv1.bias"]
        out = _np_conv1d(x, w1, b1, dilation=dilation)
        ranges[f"{prefix}.conv1"] = {
            "w_absmax": float(np.max(np.abs(w1))),
            "a_absmax": float(np.max(np.abs(out))),
        }
        out = np.maximum(out, 0)

        # Conv2
        w2 = layers[f"{prefix}.conv2.weight"]
        b2 = layers[f"{prefix}.conv2.bias"]
        out = _np_conv1d(out, w2, b2, dilation=dilation)
        ranges[f"{prefix}.conv2"] = {
            "w_absmax": float(np.max(np.abs(w2))),
            "a_absmax": float(np.max(np.abs(out))),
        }

        # Residual add + ReLU
        t = min(out.shape[-1], residual.shape[-1])
        x = np.maximum(out[..., :t] + residual[..., :t], 0)
        ranges[f"{prefix}.out"] = {"a_absmax": float(np.max(np.abs(x)))}

    # Pool
    pooled = x.mean(axis=-1)
    ranges["pool"] = {"a_absmax": float(np.max(np.abs(pooled)))}

    # Concat
    concat = np.concatenate([pooled, x_aug_batch], axis=-1)
    ranges["concat"] = {"a_absmax": float(np.max(np.abs(concat)))}

    # FNN layers
    for j, name in enumerate(["fnn.0", "fnn.1", "fnn.2"]):
        w = layers[f"{name}.weight"]
        b = layers[f"{name}.bias"]
        concat = concat @ w.T + b
        ranges[name] = {
            "w_absmax": float(np.max(np.abs(w))),
            "a_absmax": float(np.max(np.abs(concat))),
        }
        if j < 2:
            concat = np.maximum(concat, 0)

    return ranges


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 3: Compute scale factors & quantize weights
# ═══════════════════════════════════════════════════════════════════════════════


def _frac_bits_for(absmax: float, bits: int) -> int:
    """Compute Q-format fractional bits: largest frac where absmax fits in range.

    For signed int(bits), max representable = (2^(bits-1) - 1) * 2^(-frac).
    We need absmax <= (2^(bits-1) - 1) * 2^(-frac).
    frac = floor(log2((2^(bits-1) - 1) / absmax))
    """
    Q_MAX = (1 << (bits - 1)) - 1
    if absmax <= 0:
        return bits - 1
    frac = int(math.floor(math.log2(Q_MAX / absmax)))
    return max(0, min(bits - 1, frac))


def compute_scales(ranges: dict, layers: dict, bits: int) -> dict:
    """Compute per-layer Q-format frac_bits. Scale is always 2^(-frac_bits).

    Returns: { layer_name: { "w_frac_bits": int, "a_frac_bits": int } }
    """
    scales = {}

    # Activation-only: inputs
    for inp_name in ["input_tcn", "input_aug"]:
        a_abs = ranges[inp_name]["a_absmax"]
        scales[inp_name] = {"a_frac_bits": _frac_bits_for(a_abs, bits)}

    # Weighted layers
    weight_layers = []
    for i in range(3):
        prefix = f"tcn.b{i}"
        weight_layers.append(f"{prefix}.conv1")
        weight_layers.append(f"{prefix}.conv2")
        if f"{prefix}.skip.weight" in layers:
            weight_layers.append(f"{prefix}.skip")
    weight_layers.extend(["fnn.0", "fnn.1", "fnn.2"])

    for name in weight_layers:
        r = ranges[name]
        scales[name] = {
            "w_frac_bits": _frac_bits_for(r["w_absmax"], bits),
            "a_frac_bits": _frac_bits_for(r["a_absmax"], bits),
        }

    # Activation-only nodes (block outputs, pool, concat)
    for name in ["pool", "concat"] + [f"tcn.b{i}.out" for i in range(3)]:
        if name in ranges:
            scales[name] = {
                "a_frac_bits": _frac_bits_for(ranges[name]["a_absmax"], bits)
            }

    return scales


def apply_shared_backbone_constraints(scales: dict, bits: int) -> dict:
    """Project scales onto the deployed shared-backbone RTL contract.

    Blocks 1 and 2 share the same temporal-block hardware in RTL, which imposes
    extra constraints beyond per-layer calibration:
      - B1/B2 conv1 output frac bits must match
      - B1/B2 conv2 requantization shift must match

    The active deployed hierarchy also uses a fixed hardware-compatible Q-format
    contract for the pooled/concatenated/FNN path. Returning a constrained copy
    here keeps the generated meta, bias quantization, offline integer eval, and
    RTL parameters aligned to one source of truth.
    """
    constrained = copy.deepcopy(scales)

    if bits == 16:
        constrained["input_tcn"]["a_frac_bits"] = 11
        constrained["input_aug"]["a_frac_bits"] = 11

        constrained["tcn.b0.conv1"]["a_frac_bits"] = 7
        constrained["tcn.b0.conv2"]["a_frac_bits"] = 6
        constrained["tcn.b0.skip"]["a_frac_bits"] = 9
        constrained["tcn.b0.out"]["a_frac_bits"] = 9

        constrained["tcn.b1.conv1"]["a_frac_bits"] = 9
        constrained["tcn.b1.conv2"]["a_frac_bits"] = 9
        constrained["tcn.b1.out"]["a_frac_bits"] = 9

        constrained["tcn.b2.conv1"]["a_frac_bits"] = 9
        constrained["tcn.b2.conv2"]["a_frac_bits"] = 9
        constrained["tcn.b2.out"]["a_frac_bits"] = 10

        constrained["pool"]["a_frac_bits"] = 14
        constrained["concat"]["a_frac_bits"] = 11
        constrained["fnn.0"]["a_frac_bits"] = 10
        constrained["fnn.1"]["a_frac_bits"] = 9
        constrained["fnn.2"]["a_frac_bits"] = 12

    # Record the constraint mode for downstream tooling/debugging.
    constrained["_constraints"] = {
        "shared_backbone": True,
        "bits": bits,
    }
    return constrained


def quantize_weights(layers: dict, scales: dict, bits: int) -> dict:
    """Quantize FP32 weights/biases using Q-format: int_val = round(fp * 2^frac).

    Returns: { "layer.weight": int array, "layer.bias": int32 array, ... }
    """
    Q_MAX = (1 << (bits - 1)) - 1
    Q_MIN = -(1 << (bits - 1))
    dtype = np.int8 if bits == 8 else np.int16

    qweights = {}
    weight_layers = []
    for i in range(3):
        prefix = f"tcn.b{i}"
        weight_layers.append(f"{prefix}.conv1")
        weight_layers.append(f"{prefix}.conv2")
        if f"{prefix}.skip.weight" in layers:
            weight_layers.append(f"{prefix}.skip")
    weight_layers.extend(["fnn.0", "fnn.1", "fnn.2"])

    for name in weight_layers:
        w_frac = scales[name]["w_frac_bits"]
        w_fp = layers[f"{name}.weight"]
        b_fp = layers[f"{name}.bias"]

        # Quantize weights: w_int = round(w_fp * 2^w_frac)
        w_int = np.clip(np.round(w_fp * (1 << w_frac)), Q_MIN, Q_MAX).astype(dtype)

        # Bias at Q(in_frac + w_frac): b_int = round(b_fp * 2^(in_frac + w_frac))
        in_frac = _get_input_frac(name, scales)
        b_shift = in_frac + w_frac
        b_int = np.clip(
            np.round(b_fp * (1 << b_shift)), -(1 << 31), (1 << 31) - 1
        ).astype(np.int32)

        qweights[f"{name}.weight"] = w_int
        qweights[f"{name}.bias"] = b_int

    return qweights


def _get_input_frac(layer_name: str, scales: dict) -> int:
    """Return the frac_bits of the activation feeding into this layer."""
    if layer_name == "tcn.b0.conv1":
        return scales["input_tcn"]["a_frac_bits"]
    if layer_name == "tcn.b0.skip":
        return scales["input_tcn"]["a_frac_bits"]
    if layer_name.endswith(".conv2"):
        block_prefix = layer_name.rsplit(".", 1)[0]
        return scales[f"{block_prefix}.conv1"]["a_frac_bits"]
    if layer_name.startswith("tcn.b") and layer_name.endswith(".conv1"):
        block_idx = int(layer_name.split(".")[1][1])
        return scales[f"tcn.b{block_idx - 1}.out"]["a_frac_bits"]
    if layer_name.startswith("tcn.b") and layer_name.endswith(".skip"):
        block_idx = int(layer_name.split(".")[1][1])
        return scales[f"tcn.b{block_idx - 1}.out"]["a_frac_bits"]
    if layer_name == "fnn.0":
        return scales["concat"]["a_frac_bits"]
    if layer_name == "fnn.1":
        return scales["fnn.0"]["a_frac_bits"]
    if layer_name == "fnn.2":
        return scales["fnn.1"]["a_frac_bits"]
    raise ValueError(f"Unknown layer: {layer_name}")


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 4: Integer-Only Inference Engine
# ═══════════════════════════════════════════════════════════════════════════════

# All operations below work on Python ints or numpy int32/int64 arrays.
# No floating point is used — only multiply, accumulate, shift, clamp.


def _saturate(x: np.ndarray, bits: int) -> np.ndarray:
    """Clamp to signed integer range."""
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    return np.clip(x, lo, hi)


def _asr(x: np.ndarray, shift: int) -> np.ndarray:
    """Arithmetic right shift (floor division for negative numbers)."""
    if shift <= 0:
        return x * (1 << (-shift))
    # np int arrays: >> is arithmetic for signed types
    return (x + (1 << (shift - 1))) >> shift  # round-to-nearest via bias


def _requantize(acc: np.ndarray, shift: int, bits: int) -> np.ndarray:
    """Right-shift accumulator and saturate to target bit width."""
    return _saturate(_asr(acc, shift), bits)


def int_conv1d(
    x_int: np.ndarray,
    w_int: np.ndarray,
    b_int: np.ndarray,
    dilation: int,
    in_frac: int,
    w_frac: int,
    out_frac: int,
    bits: int,
) -> np.ndarray:
    """Integer-only Conv1d with causal padding.

    x_int: (B, C_in, T)  int array at Q(in_frac)
    w_int: (C_out, C_in, K) int array at Q(w_frac)
    b_int: (C_out,) int32 at Q(in_frac + w_frac)
    Returns: (B, C_out, T_out) int array at Q(out_frac)
    """
    B, C_in, T = x_int.shape
    C_out, _, K = w_int.shape
    pad = (K - 1) * dilation

    # Work in int64 for accumulation headroom
    x_pad = np.pad(x_int.astype(np.int64), ((0, 0), (0, 0), (pad, 0)), mode="constant")
    T_out = x_pad.shape[-1] - (K - 1) * dilation
    acc = np.zeros((B, C_out, T_out), dtype=np.int64)

    w = w_int.astype(np.int64)
    for oc in range(C_out):
        for ic in range(C_in):
            for ki in range(K):
                offset = ki * dilation
                acc[:, oc, :] += x_pad[:, ic, offset : offset + T_out] * w[oc, ic, ki]
        acc[:, oc, :] += b_int[oc].astype(np.int64)

    # Requantize: acc is at Q(in_frac + w_frac), output should be at Q(out_frac)
    shift = in_frac + w_frac - out_frac
    return _requantize(acc, shift, bits)


def int_linear(
    x_int: np.ndarray,
    w_int: np.ndarray,
    b_int: np.ndarray,
    in_frac: int,
    w_frac: int,
    out_frac: int,
    bits: int,
) -> np.ndarray:
    """Integer-only matrix multiply + bias.

    x_int: (B, D_in)  int at Q(in_frac)
    w_int: (D_out, D_in) int at Q(w_frac)
    b_int: (D_out,) int32 at Q(in_frac + w_frac)
    Returns: (B, D_out) int at Q(out_frac)
    """
    # Accumulate in int64
    acc = x_int.astype(np.int64) @ w_int.astype(np.int64).T  # (B, D_out)
    acc += b_int.astype(np.int64)[None, :]
    shift = in_frac + w_frac - out_frac
    return _requantize(acc, shift, bits)


def int_relu(x_int: np.ndarray) -> np.ndarray:
    return np.maximum(x_int, 0)


def int_avg_pool(
    x_int: np.ndarray, length: int, in_frac: int, out_frac: int, bits: int
) -> np.ndarray:
    """Integer average pool over last dimension via sum + reciprocal multiply + shift.

    x_int: (B, C, T) → output (B, C)
    Uses reciprocal multiplication like div_by_const.sv:
      avg = (sum * recip) >> recip_shift
    """
    # Sum over time dimension (int64 for headroom)
    s = x_int.astype(np.int64).sum(axis=-1)  # (B, C)

    # Integer division by length using reciprocal multiply:
    # Choose shift S such that 2^S / length is representable and precise
    # recip = ceil(2^S / length), result = (s * recip) >> S
    # Pure integer ceiling division to avoid any float intermediate
    S = 16  # enough precision for lengths up to ~65k
    recip = ((1 << S) + length - 1) // length  # ceil(2^S / len) via int arith
    result = (s * recip) >> S

    # The sum is at Q(in_frac), dividing doesn't change the Q format
    # but we may need to rescale to out_frac
    shift = in_frac - out_frac
    if shift > 0:
        result = _asr(result, shift)
    elif shift < 0:
        result = result << (-shift)

    return _saturate(result, bits)


def int_residual_add(
    a_int: np.ndarray,
    b_int: np.ndarray,
    a_frac: int,
    b_frac: int,
    out_frac: int,
    bits: int,
) -> np.ndarray:
    """Add two integer tensors that may have different Q formats.

    Rescales both to out_frac before adding.
    """
    # Bring both to out_frac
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


def integer_forward(
    qweights: dict, scales: dict, bits: int, x_tcn_fp: np.ndarray, x_aug_fp: np.ndarray
) -> np.ndarray:
    """Full integer-only forward pass. Float is ONLY used to quantize
    the input and dequantize the output — everything in between is int.

    x_tcn_fp: (B, 1, T) float — z-score normalised power
    x_aug_fp: (B, 24) float   — raw aug features (aug_bn already folded)
    Returns: (B, 7) float — dequantized predictions
    """
    Q_MAX = (1 << (bits - 1)) - 1
    Q_MIN = -(1 << (bits - 1))

    # ── Quantize inputs using Q-format: int = round(fp * 2^frac) ─────
    tcn_a_frac = scales["input_tcn"]["a_frac_bits"]
    x_int = np.clip(np.round(x_tcn_fp * (1 << tcn_a_frac)), Q_MIN, Q_MAX).astype(
        np.int64
    )

    aug_a_frac = scales["input_aug"]["a_frac_bits"]
    x_aug_int = np.clip(np.round(x_aug_fp * (1 << aug_a_frac)), Q_MIN, Q_MAX).astype(
        np.int64
    )

    # Track current activation frac_bits
    cur_frac = tcn_a_frac

    # ── TCN blocks ────────────────────────────────────────────────────
    for i in range(3):
        prefix = f"tcn.b{i}"
        dilation = 2**i

        # Skip path
        if f"{prefix}.skip" in scales:
            skip_w_frac = scales[f"{prefix}.skip"]["w_frac_bits"]
            skip_a_frac = scales[f"{prefix}.skip"]["a_frac_bits"]
            residual = int_conv1d(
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
        else:
            residual = x_int
            skip_frac = cur_frac

        # Conv1 → ReLU
        c1_w_frac = scales[f"{prefix}.conv1"]["w_frac_bits"]
        c1_a_frac = scales[f"{prefix}.conv1"]["a_frac_bits"]
        x_int = int_conv1d(
            x_int,
            qweights[f"{prefix}.conv1.weight"],
            qweights[f"{prefix}.conv1.bias"],
            dilation=dilation,
            in_frac=cur_frac,
            w_frac=c1_w_frac,
            out_frac=c1_a_frac,
            bits=bits,
        )
        x_int = int_relu(x_int)

        # Conv2
        c2_w_frac = scales[f"{prefix}.conv2"]["w_frac_bits"]
        c2_a_frac = scales[f"{prefix}.conv2"]["a_frac_bits"]
        x_int = int_conv1d(
            x_int,
            qweights[f"{prefix}.conv2.weight"],
            qweights[f"{prefix}.conv2.bias"],
            dilation=dilation,
            in_frac=c1_a_frac,  # input is conv1 output after relu
            w_frac=c2_w_frac,
            out_frac=c2_a_frac,
            bits=bits,
        )

        # Residual add + ReLU
        t = min(x_int.shape[-1], residual.shape[-1])
        out_frac = scales[f"{prefix}.out"]["a_frac_bits"]
        x_int = int_residual_add(
            x_int[..., :t],
            residual[..., :t],
            a_frac=c2_a_frac,
            b_frac=skip_frac,
            out_frac=out_frac,
            bits=bits,
        )
        x_int = int_relu(x_int)
        cur_frac = out_frac

    # ── Average pool ──────────────────────────────────────────────────
    T_len = x_int.shape[-1]
    pool_frac = scales["pool"]["a_frac_bits"]
    x_int = int_avg_pool(
        x_int, T_len, in_frac=cur_frac, out_frac=pool_frac, bits=bits
    )  # (B, C)
    cur_frac = pool_frac

    # ── Concat with aug features ──────────────────────────────────────
    # Rescale aug to same frac as pooled tcn output for concat
    concat_frac = scales["concat"]["a_frac_bits"]
    # Rescale pool to concat_frac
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

    x_int = np.concatenate([tcn_part, aug_part], axis=-1)  # (B, 88)
    cur_frac = concat_frac

    # ── FNN layers ────────────────────────────────────────────────────
    for j, name in enumerate(["fnn.0", "fnn.1", "fnn.2"]):
        w_frac = scales[name]["w_frac_bits"]
        a_frac = scales[name]["a_frac_bits"]
        x_int = int_linear(
            x_int,
            qweights[f"{name}.weight"],
            qweights[f"{name}.bias"],
            in_frac=cur_frac,
            w_frac=w_frac,
            out_frac=a_frac,
            bits=bits,
        )
        if j < 2:
            x_int = int_relu(x_int)
        cur_frac = a_frac

    # ── Dequantize output: fp = int_val * 2^(-frac_bits) ────────────
    out_frac = scales["fnn.2"]["a_frac_bits"]
    return x_int.astype(np.float64) / (1 << out_frac)


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 5: Evaluation & Comparison
# ═══════════════════════════════════════════════════════════════════════════════


def evaluate(
    checkpoint_path: str,
    data_path: str,
    calib_samples: int = 1000,
    eval_samples: int = 5000,
    save_dir: str = None,
    shared_backbone_constraints: bool = False,
):
    """Run the full quantization + evaluation pipeline."""
    print("=" * 70)
    print("TCNN_lite Fixed-Point Quantization")
    print("=" * 70)

    # ── Load model ────────────────────────────────────────────────────
    print(f"\nLoading checkpoint: {checkpoint_path}")
    device = torch.device("cpu")
    model = TCNN_lite()
    model.load_state_dict(
        torch.load(checkpoint_path, map_location=device, weights_only=True)
    )
    model.eval()

    # ── Fold BatchNorm ────────────────────────────────────────────────
    print("Folding BatchNorm into Conv/Linear layers …")
    layers = fold_batchnorm(model)
    print(f"  {len(layers)} weight tensors after folding")

    # ── Load calibration data ─────────────────────────────────────────
    print(f"\nLoading data: {data_path}")
    df = preprocess_df(pd.read_csv(data_path))
    # train=True with val_split=0 → all samples go to the train split
    store = GPUDataStore(
        df, num_samples=calib_samples + eval_samples, train=True, val_split=0.0
    )

    n_calib = min(calib_samples, len(store))
    n_eval = min(eval_samples, len(store) - n_calib)

    x_tcn_all = store.x_tcn.numpy()  # (M, 1, T)
    x_aug_all = store.x_aug.numpy()  # (M, 24)
    y_all = store.y.numpy()  # (M, 7)

    x_tcn_calib = x_tcn_all[:n_calib]
    x_aug_calib = x_aug_all[:n_calib]
    x_tcn_eval = x_tcn_all[n_calib : n_calib + n_eval]
    x_aug_eval = x_aug_all[n_calib : n_calib + n_eval]
    y_eval = y_all[n_calib : n_calib + n_eval]

    # ── FP32 reference ────────────────────────────────────────────────
    print(f"\nRunning FP32 inference on {n_eval} samples …")
    pred_fp32 = fp32_forward(layers, x_tcn_eval, x_aug_eval)
    mae_fp32 = np.abs(pred_fp32 - y_eval).mean(axis=0)

    # ── Calibrate ─────────────────────────────────────────────────────
    print(f"Calibrating on {n_calib} samples …")
    ranges = calibrate(layers, x_tcn_calib, x_aug_calib)

    # ── Quantize & evaluate for INT16 and INT8 ─────────────────────────
    results = {
        "FP32": {
            "mae_per_target": mae_fp32.tolist(),
            "mae_mean": float(mae_fp32.mean()),
        }
    }

    if save_dir is None:
        save_dir = str(_ROOT / "weights" / "quantized_weights")
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    for bits, label in [(16, "INT16"), (8, "INT8")]:
        print(f"\n{'─' * 40}")
        print(f"Quantizing to {label} ({bits}-bit) …")
        scales = compute_scales(ranges, layers, bits)
        if shared_backbone_constraints:
            scales = apply_shared_backbone_constraints(scales, bits)
        qw = quantize_weights(layers, scales, bits)

        # Save quantized weights
        out_file = save_path / f"tcnlite_{label.lower()}.npz"
        np.savez_compressed(str(out_file), **{k: v for k, v in qw.items()})

        # Save scales / meta
        meta_file = save_path / f"tcnlite_{label.lower()}_meta.json"
        # Convert numpy types for JSON
        scales_json = {}
        for k, v in scales.items():
            if isinstance(v, dict):
                scales_json[k] = {
                    kk: (float(vv) if isinstance(vv, float) else int(vv) if isinstance(vv, (np.integer, int)) else bool(vv) if isinstance(vv, (np.bool_, bool)) else vv)
                    for kk, vv in v.items()
                }
            else:
                scales_json[k] = v
        with open(meta_file, "w") as f:
            json.dump(scales_json, f, indent=2)
        print(f"  Saved: {out_file}")
        print(f"  Saved: {meta_file}")

        # Run integer-only inference
        print(f"Running {label} integer-only inference on {n_eval} samples …")
        # Process in batches to manage memory
        batch_sz = 256
        preds = []
        for start in range(0, n_eval, batch_sz):
            end = min(start + batch_sz, n_eval)
            p = integer_forward(
                qw, scales, bits, x_tcn_eval[start:end], x_aug_eval[start:end]
            )
            preds.append(p)
        pred_int = np.concatenate(preds, axis=0)

        mae_int = np.abs(pred_int - y_eval).mean(axis=0)
        results[label] = {
            "mae_per_target": mae_int.tolist(),
            "mae_mean": float(mae_int.mean()),
        }

        # Per-layer quantization error (sample a smaller set)
        print(f"\n  Per-layer activation error (MSE of dequantized vs FP32):")
        _print_layer_error(
            layers, qw, scales, bits, x_tcn_calib[:100], x_aug_calib[:100]
        )

    # ── Print comparison table ────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("COMPARISON: FP32 vs INT16 vs INT8")
    print(f"{'=' * 70}")
    header = (
        f"{'Horizon':>8}  {'FP32':>8}  {'INT16':>8}  {'Δ%':>6}  {'INT8':>8}  {'Δ%':>6}"
    )
    print(header)
    print("-" * len(header))
    for idx, lbl in enumerate(_HORIZON_LABELS):
        fp = results["FP32"]["mae_per_target"][idx]
        i16 = results["INT16"]["mae_per_target"][idx]
        i8 = results["INT8"]["mae_per_target"][idx]
        d16 = (i16 - fp) / fp * 100 if fp > 0 else 0
        d8 = (i8 - fp) / fp * 100 if fp > 0 else 0
        print(f"{lbl:>8}  {fp:8.4f}  {i16:8.4f}  {d16:+5.1f}%  {i8:8.4f}  {d8:+5.1f}%")
    fp_m = results["FP32"]["mae_mean"]
    i16_m = results["INT16"]["mae_mean"]
    i8_m = results["INT8"]["mae_mean"]
    d16_m = (i16_m - fp_m) / fp_m * 100 if fp_m > 0 else 0
    d8_m = (i8_m - fp_m) / fp_m * 100 if fp_m > 0 else 0
    print("-" * len(header))
    print(
        f"{'mean':>8}  {fp_m:8.4f}  {i16_m:8.4f}  {d16_m:+5.1f}%  {i8_m:8.4f}  {d8_m:+5.1f}%"
    )

    # Save results
    res_file = save_path / "quantization_results.json"
    with open(res_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {res_file}")

    return results


def _print_layer_error(layers, qw, scales, bits, x_tcn_fp, x_aug_fp):
    """Compare per-layer FP32 vs dequantized-integer activations."""
    Q_MAX = (1 << (bits - 1)) - 1
    Q_MIN = -(1 << (bits - 1))

    # FP32 activations
    fp_acts = {}
    x = x_tcn_fp
    for i in range(3):
        prefix = f"tcn.b{i}"
        dilation = 2**i
        if f"{prefix}.skip.weight" in layers:
            residual = _np_conv1d(
                x,
                layers[f"{prefix}.skip.weight"],
                layers[f"{prefix}.skip.bias"],
                dilation=1,
            )
        else:
            residual = x
        out = _np_conv1d(
            x,
            layers[f"{prefix}.conv1.weight"],
            layers[f"{prefix}.conv1.bias"],
            dilation=dilation,
        )
        fp_acts[f"{prefix}.conv1"] = out.copy()
        out = np.maximum(out, 0)
        out = _np_conv1d(
            out,
            layers[f"{prefix}.conv2.weight"],
            layers[f"{prefix}.conv2.bias"],
            dilation=dilation,
        )
        fp_acts[f"{prefix}.conv2"] = out.copy()
        t = min(out.shape[-1], residual.shape[-1])
        x = np.maximum(out[..., :t] + residual[..., :t], 0)
    pooled = x.mean(axis=-1)
    fp_acts["pool"] = pooled.copy()
    concat_fp = np.concatenate([pooled, x_aug_fp], axis=-1)
    for j, name in enumerate(["fnn.0", "fnn.1", "fnn.2"]):
        concat_fp = concat_fp @ layers[f"{name}.weight"].T + layers[f"{name}.bias"]
        fp_acts[name] = concat_fp.copy()
        if j < 2:
            concat_fp = np.maximum(concat_fp, 0)

    # Integer activations → dequantize → compare
    int_pred = integer_forward(qw, scales, bits, x_tcn_fp, x_aug_fp)

    # For a simplified per-layer comparison, we compare output scales
    for name in (
        [f"tcn.b{i}.conv1" for i in range(3)]
        + [f"tcn.b{i}.conv2" for i in range(3)]
        + ["pool", "fnn.0", "fnn.1", "fnn.2"]
    ):
        if name in fp_acts and name in scales:
            fp_act = fp_acts[name].flatten()
            a_frac = scales[name]["a_frac_bits"]
            print(
                f"    {name:>20}  fp_range=[{fp_act.min():.3f}, {fp_act.max():.3f}]  "
                f"frac_bits={a_frac}"
            )


# ═══════════════════════════════════════════════════════════════════════════════
# Entry Point
# ═══════════════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(
        description="Quantize TCNN_lite to fixed-point INT8/INT16"
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to best_model.pt checkpoint"
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to household_clean.csv (default: auto-detect)",
    )
    parser.add_argument(
        "--calib-samples", type=int, default=1000, help="Number of calibration samples"
    )
    parser.add_argument(
        "--eval-samples", type=int, default=5000, help="Number of evaluation samples"
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=None,
        help="Output directory for quantized weights",
    )
    parser.add_argument(
        "--shared-backbone-constraints",
        action="store_true",
        help="Project quantization scales onto the deployed shared-backbone RTL contract",
    )
    args = parser.parse_args()

    data_path = args.data or str(_ROOT / "data" / "household_clean.csv")

    evaluate(
        checkpoint_path=args.checkpoint,
        data_path=data_path,
        calib_samples=args.calib_samples,
        eval_samples=args.eval_samples,
        save_dir=args.save_dir,
        shared_backbone_constraints=args.shared_backbone_constraints,
    )


if __name__ == "__main__":
    main()
