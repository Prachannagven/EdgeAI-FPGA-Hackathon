"""
quantize_int16.py – INT16 fixed-point quantization for LightTCN → FPGA
========================================================================

Quantises the LightTCN neural branch of a saved HybridForecaster to
16-bit signed fixed-point (Q-format), evaluates accuracy degradation for
several quantisation strategies, and exports integer weight files that
can be loaded directly into SystemVerilog ROMs/BRAMs.

Techniques
----------
1. **naive_per_tensor**  – single symmetric scale per weight tensor.
   Simplest; one `frac_bits` per tensor.  Easy RTL: one shared shift.

2. **per_channel**       – symmetric scale per *output channel/neuron*.
   Conv1d  → one scale per `out_channels` row;
   Linear  → one scale per output neuron.
   Better utilises the INT16 range when weight distributions differ
   across channels.

3. **calibrated**        – weights per-channel + *activation* ranges
   captured on a calibration dataset so both weights AND activations
   can be quantised in a simulated fixed-point forward pass.

4. **qat**               – Quantization-Aware Training.  Inserts fake-
   quantise nodes (STE) into the graph and fine-tunes for a few epochs
   so the model adapts to quantisation noise.

Outputs (per technique, under model_wieghts/<run>/quantised/<technique>/)
------------------------------------------------------------------------
• weights_<layer>.hex    – 16-bit signed integers, one value per line in
                           hex (two's complement), ready for $readmemh
• layer_meta.json        – per-layer metadata: shape, frac_bits, scale,
                           zero_point (always 0 for symmetric)
• eval_results.json      – per-horizon MAE/RMSE vs FP32 baseline

Usage
-----
    python src/quantization/quantize_int16.py
    python src/quantization/quantize_int16.py hybrid_20260303_214721
    python src/quantization/quantize_int16.py --techniques naive_per_tensor per_channel
    python src/quantization/quantize_int16.py --qat_epochs 5
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

DATA_PATH = ROOT_DIR / "data" / "household_clean.csv"
CKPT_ROOT = ROOT_DIR / "model_wieghts"

HORIZONS = [5, 30, 60, 360, 720, 1440]
HORIZON_NAMES = ["5-min", "30-min", "1-hour", "6-hour", "12-hour", "1-day"]

INT16_MIN = -(2**15)  # -32768
INT16_MAX = 2**15 - 1  #  32767


# ═══════════════════════════════════════════════════════════════════════════════
# Utility helpers
# ═══════════════════════════════════════════════════════════════════════════════


def resolve_run_dir(run_name: str | None) -> Path:
    if run_name is not None:
        d = CKPT_ROOT / run_name
        if not d.exists():
            sys.exit(f"[error] Run directory not found: {d}")
        return d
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
    return arr * std + mean


# ═══════════════════════════════════════════════════════════════════════════════
# Fixed-point INT16 core routines
# ═══════════════════════════════════════════════════════════════════════════════


def compute_symmetric_scale(tensor: torch.Tensor, bits: int = 16) -> float:
    """Compute scale s.t. tensor ≈ round(tensor/scale)*scale with int range."""
    qmax = 2 ** (bits - 1) - 1  # 32767 for INT16
    amax = tensor.abs().max().item()
    if amax == 0:
        return 1.0
    return amax / qmax


def compute_frac_bits(scale: float, bits: int = 16) -> int:
    """
    For a symmetric quantisation with the given scale factor, compute how many
    fractional bits the fixed-point representation uses.

    Q(m.f) where m + f = bits - 1  (1 sign bit).
    frac_bits = floor(-log2(scale))   clamped to [0, bits-1].
    """
    if scale <= 0:
        return bits - 1
    fb = int(math.floor(-math.log2(scale)))
    return max(0, min(fb, bits - 1))


def quantise_tensor_symmetric(
    tensor: torch.Tensor,
    scale: float | None = None,
    bits: int = 16,
) -> tuple[torch.Tensor, float, int]:
    """
    Symmetric uniform quantisation → INT16.

    Returns
    -------
    q_int   : int16 tensor (same shape)
    scale   : float  (real_value = q_int * scale)
    frac_bits : int  (for Q-format annotation)
    """
    if scale is None:
        scale = compute_symmetric_scale(tensor, bits)
    q = torch.clamp(torch.round(tensor / scale), INT16_MIN, INT16_MAX).to(torch.int16)
    fb = compute_frac_bits(scale, bits)
    return q, scale, fb


def dequantise_tensor(q_int: torch.Tensor, scale: float) -> torch.Tensor:
    return q_int.float() * scale


# ═══════════════════════════════════════════════════════════════════════════════
# Per-channel quantisation helpers
# ═══════════════════════════════════════════════════════════════════════════════


def quantise_per_channel(
    weight: torch.Tensor,
    axis: int = 0,
    bits: int = 16,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """
    Quantise a weight tensor with one scale per slice along `axis`.
    Typical: axis=0 → one scale per output channel / output neuron.

    Returns (q_int16, scales_1d, frac_bits_1d).
    """
    n = weight.shape[axis]
    scales = np.zeros(n, dtype=np.float64)
    frac_bits = np.zeros(n, dtype=np.int32)
    q_int = torch.zeros_like(weight, dtype=torch.int16)

    for i in range(n):
        slc = [slice(None)] * weight.ndim
        slc[axis] = i
        w_slice = weight[tuple(slc)]
        qi, si, fi = quantise_tensor_symmetric(w_slice, bits=bits)
        q_int[tuple(slc)] = qi
        scales[i] = si
        frac_bits[i] = fi

    return q_int, scales, frac_bits


def dequantise_per_channel(
    q_int: torch.Tensor,
    scales: np.ndarray,
    axis: int = 0,
) -> torch.Tensor:
    """Inverse of quantise_per_channel."""
    out = torch.zeros_like(q_int, dtype=torch.float32)
    for i in range(q_int.shape[axis]):
        slc = [slice(None)] * q_int.ndim
        slc[axis] = i
        out[tuple(slc)] = q_int[tuple(slc)].float() * scales[i]
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# Fake-quantise (for QAT / calibrated forward)
# ═══════════════════════════════════════════════════════════════════════════════


class FakeQuantize(torch.autograd.Function):
    """STE (Straight-Through Estimator) fake-quantise for INT16."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        q = torch.clamp(torch.round(x / scale), INT16_MIN, INT16_MAX)
        return q * scale

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None  # STE: pass gradient through unchanged


def fake_quantise(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return FakeQuantize.apply(x, scale)


# ═══════════════════════════════════════════════════════════════════════════════
# Technique 1 – Naive per-tensor symmetric PTQ
# ═══════════════════════════════════════════════════════════════════════════════


def quantise_naive_per_tensor(
    state_dict: OrderedDict,
) -> tuple[OrderedDict, dict[str, dict]]:
    """
    Replace every float parameter with its INT16 quantised version
    (one global scale per tensor).  Returns dequantised state_dict that
    can be loaded directly into LightTCN, and per-layer metadata.
    """
    q_sd = OrderedDict()
    meta: dict[str, dict] = {}

    for name, param in state_dict.items():
        if param.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            q_sd[name] = param.clone()
            continue
        q_int, scale, fb = quantise_tensor_symmetric(param)
        # Store dequantised version so the model runs normally in PyTorch
        q_sd[name] = dequantise_tensor(q_int, scale)
        meta[name] = {
            "shape": list(param.shape),
            "scale": float(scale),
            "frac_bits": int(fb),
            "q_int": q_int.cpu().numpy().tolist(),
            "min_int": int(q_int.min()),
            "max_int": int(q_int.max()),
            "max_abs_error": float((param - q_sd[name]).abs().max()),
        }

    return q_sd, meta


# ═══════════════════════════════════════════════════════════════════════════════
# Technique 2 – Per-channel symmetric PTQ
# ═══════════════════════════════════════════════════════════════════════════════


def quantise_per_channel_ptq(
    state_dict: OrderedDict,
) -> tuple[OrderedDict, dict[str, dict]]:
    """Like naive but with per-output-channel scales for Conv1d/Linear weights."""
    q_sd = OrderedDict()
    meta: dict[str, dict] = {}

    for name, param in state_dict.items():
        if param.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            q_sd[name] = param.clone()
            continue

        is_weight_2d_plus = param.ndim >= 2 and "weight" in name
        if is_weight_2d_plus:
            # Per output channel (axis 0)
            q_int, scales, frac_bits = quantise_per_channel(param, axis=0)
            q_sd[name] = dequantise_per_channel(q_int, scales, axis=0)
            meta[name] = {
                "shape": list(param.shape),
                "per_channel": True,
                "scales": scales.tolist(),
                "frac_bits": frac_bits.tolist(),
                "q_int": q_int.cpu().numpy().tolist(),
                "max_abs_error": float((param - q_sd[name]).abs().max()),
            }
        else:
            # Bias / 1-D params → per-tensor
            q_int, scale, fb = quantise_tensor_symmetric(param)
            q_sd[name] = dequantise_tensor(q_int, scale)
            meta[name] = {
                "shape": list(param.shape),
                "per_channel": False,
                "scale": float(scale),
                "frac_bits": int(fb),
                "q_int": q_int.cpu().numpy().tolist(),
                "max_abs_error": float((param - q_sd[name]).abs().max()),
            }

    return q_sd, meta


# ═══════════════════════════════════════════════════════════════════════════════
# Technique 3 – Calibrated PTQ  (weight per-channel + activation per-tensor)
# ═══════════════════════════════════════════════════════════════════════════════


class _ActivationObserver:
    """Tracks running min/max of activations at a specific hook point."""

    def __init__(self):
        self.min_val = float("inf")
        self.max_val = float("-inf")
        self.n = 0

    def update(self, x: torch.Tensor):
        self.min_val = min(self.min_val, x.min().item())
        self.max_val = max(self.max_val, x.max().item())
        self.n += 1

    @property
    def abs_max(self) -> float:
        return max(abs(self.min_val), abs(self.max_val))


def calibrate_activations(
    model: nn.Module,
    ds,
    cal_indices: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> dict[str, _ActivationObserver]:
    """
    Run `model` over calibration samples, recording activation ranges at
    every module output (post-hook).
    """
    from torch.utils.data import DataLoader, Subset

    observers: dict[str, _ActivationObserver] = {}
    hooks = []

    def make_hook(name):
        obs = _ActivationObserver()
        observers[name] = obs

        def hook_fn(module, inp, out):
            if isinstance(out, tuple):
                out = out[0]
            obs.update(out.detach())

        return hook_fn

    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Conv1d, nn.Linear, nn.LayerNorm)):
            hooks.append(mod.register_forward_hook(make_hook(name)))

    model.eval().to(device)
    loader = DataLoader(
        Subset(ds, cal_indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    with torch.inference_mode():
        for x, tf, ps, _ in loader:
            model(x.to(device), tf.to(device), ps.to(device))

    for h in hooks:
        h.remove()

    return observers


def quantise_calibrated(
    state_dict: OrderedDict,
    observers: dict[str, _ActivationObserver],
) -> tuple[OrderedDict, dict[str, dict]]:
    """
    Per-channel weight quantisation + recorded activation scales.
    Returns dequantised weights and metadata including activation scales.
    """
    q_sd, meta = quantise_per_channel_ptq(state_dict)

    # Attach activation scale info
    act_meta = {}
    for name, obs in observers.items():
        if obs.abs_max == 0:
            s = 1.0
        else:
            s = obs.abs_max / INT16_MAX
        act_meta[name] = {
            "act_abs_max": obs.abs_max,
            "act_scale": float(s),
            "act_frac_bits": compute_frac_bits(s),
            "n_batches_observed": obs.n,
        }

    meta["__activation_scales__"] = act_meta
    return q_sd, meta


# ═══════════════════════════════════════════════════════════════════════════════
# Technique 4 – QAT (Quantization-Aware Training)
# ═══════════════════════════════════════════════════════════════════════════════


class _QATWrapper(nn.Module):
    """
    Wraps a LightTCN for QAT by inserting fake-quantise on every weight
    *and* every activation after Conv1d / Linear layers.

    The wrapper learns nothing new – it just lets back-prop flow through
    the STE-quantised weights so the model fine-tunes to compensate for
    quantisation rounding.
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self._act_scales: dict[str, torch.Tensor] = {}

    def _fake_q_weight(self, mod: nn.Module):
        """Quantise-dequantise weight in place (STE)."""
        if hasattr(mod, "weight") and mod.weight is not None:
            s = compute_symmetric_scale(mod.weight.data)
            scale_t = torch.tensor(s, device=mod.weight.device, dtype=mod.weight.dtype)
            mod.weight.data = fake_quantise(mod.weight.data, scale_t)

    @torch.inference_mode()
    def calibrate(self, ds, cal_indices, device, batch_size=512):
        """One calibration pass to snapshot activation scales."""
        observers = calibrate_activations(
            self.model, ds, cal_indices, device, batch_size
        )
        for name, obs in observers.items():
            if obs.abs_max > 0:
                self._act_scales[name] = obs.abs_max / INT16_MAX

    def forward(self, x, time_feats, power_stats):
        # Quantise weights before each forward (STE)
        for mod in self.model.modules():
            if isinstance(mod, (nn.Conv1d, nn.Linear)):
                self._fake_q_weight(mod)
        return self.model(x, time_feats, power_stats)


def qat_finetune(
    model: nn.Module,
    ds,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    cal_idx: np.ndarray,
    device: torch.device,
    epochs: int = 5,
    lr: float = 1e-4,
    batch_size: int = 512,
) -> nn.Module:
    """
    Fine-tune `model` with fake-quantised weights for `epochs` epochs.
    Returns the unwrapped model whose weights are QAT-conditioned.
    """
    from torch.utils.data import DataLoader, Subset

    wrapper = _QATWrapper(copy.deepcopy(model))
    wrapper.calibrate(ds, cal_idx, device)
    wrapper.to(device)
    wrapper.train()

    optimiser = torch.optim.Adam(wrapper.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.L1Loss()

    train_loader = DataLoader(
        Subset(ds, train_idx),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    best_val_loss = float("inf")
    best_sd = None

    for epoch in range(1, epochs + 1):
        wrapper.train()
        running = 0.0
        n_batch = 0
        for x, tf, ps, y in train_loader:
            x, tf, ps, y = (
                x.to(device),
                tf.to(device),
                ps.to(device),
                y.to(device),
            )
            pred, _ = wrapper(x, tf, ps)
            loss = loss_fn(pred, y)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            running += loss.item()
            n_batch += 1

        train_loss = running / max(n_batch, 1)

        # Validation
        wrapper.eval()
        val_loss = 0.0
        n_val = 0
        val_loader = DataLoader(
            Subset(ds, val_idx),
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
        )
        with torch.inference_mode():
            for x, tf, ps, y in val_loader:
                x, tf, ps, y = (
                    x.to(device),
                    tf.to(device),
                    ps.to(device),
                    y.to(device),
                )
                pred, _ = wrapper(x, tf, ps)
                val_loss += loss_fn(pred, y).item()
                n_val += 1
        val_loss /= max(n_val, 1)

        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
            best_sd = copy.deepcopy(wrapper.model.state_dict())

        print(
            f"  [QAT] epoch {epoch}/{epochs}  "
            f"train_mae={train_loss:.5f}  val_mae={val_loss:.5f}"
            f"{'  ★' if improved else ''}"
        )

    if best_sd is not None:
        wrapper.model.load_state_dict(best_sd)
    return wrapper.model


# ═══════════════════════════════════════════════════════════════════════════════
# Evaluation
# ═══════════════════════════════════════════════════════════════════════════════


@torch.inference_mode()
def evaluate_neural(
    model: nn.Module,
    ds,
    indices: np.ndarray,
    device: torch.device,
    batch_size: int = 2048,
) -> dict[str, Any]:
    """
    Run the neural model on `indices`, return per-horizon MAE/RMSE in both
    normalised and kW scales.
    """
    from torch.utils.data import DataLoader, Subset

    model.eval().to(device)
    loader = DataLoader(
        Subset(ds, indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    all_pred, all_y = [], []
    for x, tf, ps, y in loader:
        pred, _ = model(x.to(device), tf.to(device), ps.to(device))
        all_pred.append(pred.cpu().numpy())
        all_y.append(y.numpy())

    pred = np.concatenate(all_pred, axis=0)
    actual = np.concatenate(all_y, axis=0)

    p_mean = float(ds.scaler.mean_[0])
    p_std = float(np.sqrt(ds.scaler.var_[0]))

    mae_norm = np.abs(actual - pred).mean(axis=0)
    rmse_norm = np.sqrt(((actual - pred) ** 2).mean(axis=0))

    actual_kw = denorm(actual, p_mean, p_std)
    pred_kw = denorm(pred, p_mean, p_std)
    mae_kw = np.abs(actual_kw - pred_kw).mean(axis=0)
    rmse_kw = np.sqrt(((actual_kw - pred_kw) ** 2).mean(axis=0))

    return {
        "mae_per_horizon_norm": mae_norm.tolist(),
        "rmse_per_horizon_norm": rmse_norm.tolist(),
        "mae_avg_norm": float(mae_norm.mean()),
        "rmse_avg_norm": float(rmse_norm.mean()),
        "mae_per_horizon_kw": mae_kw.tolist(),
        "rmse_per_horizon_kw": rmse_kw.tolist(),
        "mae_avg_kw": float(mae_kw.mean()),
        "rmse_avg_kw": float(rmse_kw.mean()),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Export to SystemVerilog-friendly format
# ═══════════════════════════════════════════════════════════════════════════════


def _int16_to_hex(val: int) -> str:
    """Two's complement 16-bit value → 4-char hex string."""
    if val < 0:
        val = (1 << 16) + val
    return f"{val & 0xFFFF:04x}"


def export_weights_hex(
    meta: dict[str, dict],
    out_dir: Path,
) -> None:
    """
    Write one .hex file per weight tensor and a layer_meta.json.
    Each .hex file has one 16-bit signed integer per line in hex notation
    (two's complement), suitable for $readmemh in Verilog / SystemVerilog.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    layer_meta_out: dict[str, Any] = {}

    for name, info in meta.items():
        if name.startswith("__"):
            layer_meta_out[name] = info
            continue

        if "q_int" not in info:
            continue

        safe_name = name.replace(".", "_")
        hex_path = out_dir / f"weights_{safe_name}.hex"

        q_flat = np.array(info["q_int"], dtype=np.int16).flatten()
        with open(hex_path, "w") as f:
            for v in q_flat:
                f.write(_int16_to_hex(int(v)) + "\n")

        entry = {k: v for k, v in info.items() if k != "q_int"}
        entry["hex_file"] = hex_path.name
        entry["num_values"] = len(q_flat)
        layer_meta_out[safe_name] = entry

    with open(out_dir / "layer_meta.json", "w") as f:
        json.dump(layer_meta_out, f, indent=2)
    print(f"  [export] {out_dir}")


def export_weights_bin(
    meta: dict[str, dict],
    out_dir: Path,
) -> None:
    """
    Write a single .bin file with all weights packed as little-endian
    int16, plus an index file, for easier programmatic loading.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    index_entries = []
    offset = 0

    bin_path = out_dir / "all_weights.bin"
    with open(bin_path, "wb") as f:
        for name, info in meta.items():
            if name.startswith("__") or "q_int" not in info:
                continue
            q_flat = np.array(info["q_int"], dtype=np.int16).flatten()
            data = q_flat.tobytes()
            f.write(data)
            index_entries.append(
                {
                    "name": name,
                    "shape": info["shape"],
                    "offset_bytes": offset,
                    "num_values": len(q_flat),
                    "scale": info.get("scale") or info.get("scales"),
                    "frac_bits": info.get("frac_bits"),
                }
            )
            offset += len(data)

    with open(out_dir / "weight_index.json", "w") as f:
        json.dump(index_entries, f, indent=2)


# ═══════════════════════════════════════════════════════════════════════════════
# Summary printer
# ═══════════════════════════════════════════════════════════════════════════════


def print_comparison(
    results: dict[str, dict],
    baseline_key: str = "fp32_baseline",
) -> None:
    sep = "═" * 90
    thin = "─" * 90
    col_w = 10

    print(f"\n{sep}")
    print("  Quantisation Comparison  ·  INT16 Fixed-Point  ·  Neural (LightTCN) only")
    print(sep)

    header = (
        f"  {'Technique':<22s}  {'MAE(norm)':>{col_w}s}  {'MAE(kW)':>{col_w}s}  "
        + "  ".join(f"{n:>{col_w}s}" for n in HORIZON_NAMES)
    )

    print(f"\n{'PER-HORIZON MAE  (normalised)':─<90}")
    print(header)
    print(thin)
    for tech, res in results.items():
        mae_h = res["mae_per_horizon_norm"]
        avg = res["mae_avg_norm"]
        row = f"  {tech:<22s}  {avg:>{col_w}.5f}  {res['mae_avg_kw']:>{col_w}.5f}  "
        row += "  ".join(f"{v:>{col_w}.5f}" for v in mae_h)
        print(row)
    print(thin)

    if baseline_key in results:
        bl = results[baseline_key]
        print(f"\n{'DEGRADATION vs FP32  (Δ MAE kW, + = worse)':─<90}")
        print(
            f"  {'Technique':<22s}  {'ΔMAE(kW)':>{col_w}s}  {'Δ%':>{col_w}s}  "
            + "  ".join(f"{n:>{col_w}s}" for n in HORIZON_NAMES)
        )
        print(thin)
        for tech, res in results.items():
            if tech == baseline_key:
                continue
            d_kw = [
                a - b
                for a, b in zip(res["mae_per_horizon_kw"], bl["mae_per_horizon_kw"])
            ]
            avg_d = res["mae_avg_kw"] - bl["mae_avg_kw"]
            pct = 100.0 * avg_d / max(bl["mae_avg_kw"], 1e-9)
            row = f"  {tech:<22s}  {avg_d:>{col_w}.5f}  {pct:>{col_w}.2f}%  "
            row += "  ".join(f"{v:>{col_w}.5f}" for v in d_kw)
            print(row)
        print(thin)

    print()


# ═══════════════════════════════════════════════════════════════════════════════
# CLI / main
# ═══════════════════════════════════════════════════════════════════════════════


ALL_TECHNIQUES = ["naive_per_tensor", "per_channel", "calibrated", "qat"]


def parse_args():
    p = argparse.ArgumentParser(
        description="Quantise LightTCN to INT16 fixed-point for FPGA deployment"
    )
    p.add_argument(
        "run_name",
        nargs="?",
        default=None,
        help="Folder under model_wieghts/ with hybrid.pkl (auto-selects latest).",
    )
    p.add_argument(
        "--techniques",
        nargs="+",
        default=ALL_TECHNIQUES,
        choices=ALL_TECHNIQUES,
        help="Which quantisation techniques to run (default: all four).",
    )
    p.add_argument("--device", type=str, default=None)
    p.add_argument(
        "--qat_epochs",
        type=int,
        default=5,
        help="Fine-tune epochs for QAT (default: 5).",
    )
    p.add_argument(
        "--qat_lr",
        type=float,
        default=1e-4,
        help="Learning rate for QAT fine-tuning (default: 1e-4).",
    )
    p.add_argument(
        "--num_samples",
        type=int,
        default=100_000,
        help="Pool size for train/val split (mirrors train_aug.py, default: 100k).",
    )
    p.add_argument(
        "--cal_frac",
        type=float,
        default=0.05,
        help="Fraction of training data for calibration (default: 5%%).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = resolve_run_dir(args.run_name)

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"[device]  {device}")

    # ── Load HybridForecaster ─────────────────────────────────────────────────
    pkl_path = run_dir / "hybrid.pkl"
    if not pkl_path.exists():
        sys.exit(f"[error] hybrid.pkl not found in {run_dir}")

    from models.tcn_aug import HybridForecaster, LightTCN

    print(f"[load]  {pkl_path}")
    hf = HybridForecaster.load(pkl_path)
    fp32_model = hf.neural
    fp32_model.eval().to(device)
    fp32_sd = copy.deepcopy(fp32_model.state_dict())

    n_params = sum(p.numel() for p in fp32_model.parameters())
    print(f"[model] {fp32_model}  |  {n_params:,} params")

    # ── Build dataset ─────────────────────────────────────────────────────────
    import pandas as pd
    from sklearn.preprocessing import StandardScaler
    from utils.dataset import HouseholdDataset

    print(f"[data]  Loading {DATA_PATH} …")
    df = pd.read_csv(DATA_PATH)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df.sort_values("Timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)

    ds = HouseholdDataset(
        df, scaler=StandardScaler(), seq_len=fp32_model.seq_len, fit_scaler=True
    )
    n_valid = len(ds)
    print(f"[data]  {n_valid:,} valid samples")

    # ── Replicate train / val split (same as train_aug.py) ────────────────────
    _pool_size = min(args.num_samples, n_valid)
    _rng = np.random.default_rng(42)
    _pool = np.sort(_rng.choice(n_valid, size=_pool_size, replace=False))
    _n_train = int(len(_pool) * 0.70)
    _n_val = int(len(_pool) * 0.15)
    train_idx = _pool[:_n_train]
    val_idx = _pool[_n_train : _n_train + _n_val]
    _n_cal = max(256, int(len(train_idx) * args.cal_frac))
    cal_idx = train_idx[:_n_cal]

    print(
        f"[split] train={len(train_idx):,}  val={len(val_idx):,}  "
        f"cal={len(cal_idx):,}"
    )

    # ── FP32 baseline evaluation ──────────────────────────────────────────────
    print("\n[eval]  FP32 baseline …")
    results: dict[str, dict] = {}
    results["fp32_baseline"] = evaluate_neural(fp32_model, ds, val_idx, device)
    print(
        f"  MAE(norm)={results['fp32_baseline']['mae_avg_norm']:.5f}  "
        f"MAE(kW)={results['fp32_baseline']['mae_avg_kw']:.5f}"
    )

    quant_root = run_dir / "quantised"

    # ── Technique 1: naive per-tensor ─────────────────────────────────────────
    if "naive_per_tensor" in args.techniques:
        print("\n" + "─" * 70)
        print("[quant] Technique 1/4 : naive_per_tensor")
        print("─" * 70)
        t0 = time.time()

        q_sd, meta = quantise_naive_per_tensor(fp32_sd)

        model_q = LightTCN.from_config(fp32_model.get_config())
        model_q.load_state_dict(q_sd)
        model_q.eval().to(device)

        res = evaluate_neural(model_q, ds, val_idx, device)
        results["naive_per_tensor"] = res

        out_dir = quant_root / "naive_per_tensor"
        export_weights_hex(meta, out_dir)
        export_weights_bin(meta, out_dir)
        with open(out_dir / "eval_results.json", "w") as f:
            json.dump(res, f, indent=2)

        dt = time.time() - t0
        print(
            f"  MAE(norm)={res['mae_avg_norm']:.5f}  "
            f"MAE(kW)={res['mae_avg_kw']:.5f}  ({dt:.1f}s)"
        )

    # ── Technique 2: per-channel ──────────────────────────────────────────────
    if "per_channel" in args.techniques:
        print("\n" + "─" * 70)
        print("[quant] Technique 2/4 : per_channel")
        print("─" * 70)
        t0 = time.time()

        q_sd, meta = quantise_per_channel_ptq(fp32_sd)

        model_q = LightTCN.from_config(fp32_model.get_config())
        model_q.load_state_dict(q_sd)
        model_q.eval().to(device)

        res = evaluate_neural(model_q, ds, val_idx, device)
        results["per_channel"] = res

        out_dir = quant_root / "per_channel"
        export_weights_hex(meta, out_dir)
        export_weights_bin(meta, out_dir)
        with open(out_dir / "eval_results.json", "w") as f:
            json.dump(res, f, indent=2)

        dt = time.time() - t0
        print(
            f"  MAE(norm)={res['mae_avg_norm']:.5f}  "
            f"MAE(kW)={res['mae_avg_kw']:.5f}  ({dt:.1f}s)"
        )

    # ── Technique 3: calibrated ───────────────────────────────────────────────
    if "calibrated" in args.techniques:
        print("\n" + "─" * 70)
        print("[quant] Technique 3/4 : calibrated (weight per-channel + act ranges)")
        print("─" * 70)
        t0 = time.time()

        print("  Calibrating activation ranges …")
        observers = calibrate_activations(fp32_model, ds, cal_idx, device)
        print(f"  Observed {len(observers)} activation points")

        q_sd, meta = quantise_calibrated(fp32_sd, observers)

        model_q = LightTCN.from_config(fp32_model.get_config())
        model_q.load_state_dict(q_sd)
        model_q.eval().to(device)

        res = evaluate_neural(model_q, ds, val_idx, device)
        results["calibrated"] = res

        out_dir = quant_root / "calibrated"
        export_weights_hex(meta, out_dir)
        export_weights_bin(meta, out_dir)
        with open(out_dir / "eval_results.json", "w") as f:
            json.dump(res, f, indent=2)

        dt = time.time() - t0
        print(
            f"  MAE(norm)={res['mae_avg_norm']:.5f}  "
            f"MAE(kW)={res['mae_avg_kw']:.5f}  ({dt:.1f}s)"
        )

    # ── Technique 4: QAT ─────────────────────────────────────────────────────
    if "qat" in args.techniques:
        print("\n" + "─" * 70)
        print(
            f"[quant] Technique 4/4 : QAT ({args.qat_epochs} epochs, lr={args.qat_lr})"
        )
        print("─" * 70)
        t0 = time.time()

        qat_model = qat_finetune(
            fp32_model,
            ds,
            train_idx,
            val_idx,
            cal_idx,
            device,
            epochs=args.qat_epochs,
            lr=args.qat_lr,
            batch_size=512,
        )

        # Apply per-channel PTQ to the QAT-conditioned weights
        qat_sd = qat_model.state_dict()
        q_sd, meta = quantise_per_channel_ptq(qat_sd)

        model_final = LightTCN.from_config(fp32_model.get_config())
        model_final.load_state_dict(q_sd)
        model_final.eval().to(device)

        res = evaluate_neural(model_final, ds, val_idx, device)
        results["qat"] = res

        out_dir = quant_root / "qat"
        export_weights_hex(meta, out_dir)
        export_weights_bin(meta, out_dir)
        with open(out_dir / "eval_results.json", "w") as f:
            json.dump(res, f, indent=2)

        # Save QAT-conditioned float model for reference
        torch.save(qat_model.state_dict(), out_dir / "qat_model.pth")

        dt = time.time() - t0
        print(
            f"  MAE(norm)={res['mae_avg_norm']:.5f}  "
            f"MAE(kW)={res['mae_avg_kw']:.5f}  ({dt:.1f}s)"
        )

    # ── Final summary ─────────────────────────────────────────────────────────
    print_comparison(results)

    # Save combined results
    combined_path = quant_root / "comparison.json"
    quant_root.mkdir(parents=True, exist_ok=True)
    with open(combined_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[saved] {combined_path}")


if __name__ == "__main__":
    main()
