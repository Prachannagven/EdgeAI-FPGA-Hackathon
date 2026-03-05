"""
quantize_int8.py – INT8 fixed-point quantization for LightTCN → FPGA
======================================================================

Quantises the LightTCN neural branch of a saved HybridForecaster to
8-bit signed fixed-point (Q-format) and evaluates accuracy degradation
for four quantisation strategies.

INT8 context
------------
INT8 has only 256 levels (−128 … 127) vs INT16's 65 536.  For a model
as small as LightTCN, some degradation is expected on the PTQ methods;
QAT is therefore more important here than for INT16.

Techniques
----------
1. naive_per_tensor  – one symmetric scale per weight tensor
2. per_channel       – one symmetric scale per output channel / neuron
3. calibrated        – per-channel weights + activation ranges from data
4. qat               – STE fake-quant fine-tuning, then per-channel PTQ

Outputs (under model_wieghts/<run>/quantised_int8/<technique>/)
---------------------------------------------------------------
• weights_<layer>.hex    – 8-bit signed, one value per line as 2-char
                           hex (two's complement), ready for $readmemh
• all_weights.bin        – packed int8 binary + weight_index.json
• layer_meta.json        – shape, scale/frac_bits per layer/channel
• eval_results.json      – per-horizon MAE/RMSE vs FP32 baseline
• comparison.json        – all techniques side-by-side

Usage
-----
    python src/quantization/quantize_int8.py
    python src/quantization/quantize_int8.py hybrid_20260303_214721
    python src/quantization/quantize_int8.py --techniques naive_per_tensor per_channel
    python src/quantization/quantize_int8.py --qat_epochs 10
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

INT8_MIN = -(2**7)  # -128
INT8_MAX = 2**7 - 1  #  127
BITS = 8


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
# Fixed-point INT8 core routines
# ═══════════════════════════════════════════════════════════════════════════════


def compute_symmetric_scale(tensor: torch.Tensor) -> float:
    """Max-abs symmetric scale → INT8 range."""
    qmax = INT8_MAX  # 127
    amax = tensor.abs().max().item()
    if amax == 0:
        return 1.0
    return amax / qmax


def compute_frac_bits(scale: float) -> int:
    """
    Q-format fractional bits for a given scale.
    frac_bits = floor(-log2(scale)), clamped to [0, BITS-1].
    """
    if scale <= 0:
        return BITS - 1
    fb = int(math.floor(-math.log2(scale)))
    return max(0, min(fb, BITS - 1))


def quantise_tensor_symmetric(
    tensor: torch.Tensor,
    scale: float | None = None,
) -> tuple[torch.Tensor, float, int]:
    """
    Symmetric uniform quantisation → INT8.

    Returns (q_int8, scale, frac_bits).
    """
    if scale is None:
        scale = compute_symmetric_scale(tensor)
    q = torch.clamp(torch.round(tensor / scale), INT8_MIN, INT8_MAX).to(torch.int8)
    fb = compute_frac_bits(scale)
    return q, scale, fb


def dequantise_tensor(q_int: torch.Tensor, scale: float) -> torch.Tensor:
    return q_int.float() * scale


# ═══════════════════════════════════════════════════════════════════════════════
# Per-channel quantisation helpers
# ═══════════════════════════════════════════════════════════════════════════════


def quantise_per_channel(
    weight: torch.Tensor,
    axis: int = 0,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """One scale per slice along `axis` (output channel). Returns (q_int8, scales, frac_bits)."""
    n = weight.shape[axis]
    scales = np.zeros(n, dtype=np.float64)
    frac_bits = np.zeros(n, dtype=np.int32)
    q_int = torch.zeros_like(weight, dtype=torch.int8)

    for i in range(n):
        slc = [slice(None)] * weight.ndim
        slc[axis] = i
        w_slice = weight[tuple(slc)]
        qi, si, fi = quantise_tensor_symmetric(w_slice)
        q_int[tuple(slc)] = qi
        scales[i] = si
        frac_bits[i] = fi

    return q_int, scales, frac_bits


def dequantise_per_channel(
    q_int: torch.Tensor,
    scales: np.ndarray,
    axis: int = 0,
) -> torch.Tensor:
    out = torch.zeros_like(q_int, dtype=torch.float32)
    for i in range(q_int.shape[axis]):
        slc = [slice(None)] * q_int.ndim
        slc[axis] = i
        out[tuple(slc)] = q_int[tuple(slc)].float() * scales[i]
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# Fake-quantise (STE, used by QAT)
# ═══════════════════════════════════════════════════════════════════════════════


class FakeQuantize(torch.autograd.Function):
    """Straight-Through Estimator fake-quantise for INT8."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        q = torch.clamp(torch.round(x / scale), INT8_MIN, INT8_MAX)
        return q * scale

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


def fake_quantise(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return FakeQuantize.apply(x, scale)


# ═══════════════════════════════════════════════════════════════════════════════
# Technique 1 – Naive per-tensor symmetric PTQ
# ═══════════════════════════════════════════════════════════════════════════════


def quantise_naive_per_tensor(
    state_dict: OrderedDict,
) -> tuple[OrderedDict, dict[str, dict]]:
    q_sd = OrderedDict()
    meta: dict[str, dict] = {}

    for name, param in state_dict.items():
        if param.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            q_sd[name] = param.clone()
            continue
        q_int, scale, fb = quantise_tensor_symmetric(param)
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
    q_sd = OrderedDict()
    meta: dict[str, dict] = {}

    for name, param in state_dict.items():
        if param.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            q_sd[name] = param.clone()
            continue

        is_weight_2d_plus = param.ndim >= 2 and "weight" in name
        if is_weight_2d_plus:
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
# Technique 3 – Calibrated PTQ (weight per-channel + activation ranges)
# ═══════════════════════════════════════════════════════════════════════════════


class _ActivationObserver:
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
    aug_ds,
    device: torch.device,
    batch_size: int = 512,
) -> dict[str, _ActivationObserver]:
    from torch.utils.data import DataLoader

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
        aug_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    with torch.inference_mode():
        for x, aug, _ in loader:
            model(x.to(device), aug.to(device))

    for h in hooks:
        h.remove()

    return observers


def quantise_calibrated(
    state_dict: OrderedDict,
    observers: dict[str, _ActivationObserver],
) -> tuple[OrderedDict, dict[str, dict]]:
    q_sd, meta = quantise_per_channel_ptq(state_dict)

    act_meta = {}
    for name, obs in observers.items():
        s = (obs.abs_max / INT8_MAX) if obs.abs_max > 0 else 1.0
        act_meta[name] = {
            "act_abs_max": obs.abs_max,
            "act_scale": float(s),
            "act_frac_bits": compute_frac_bits(s),
            "n_batches_observed": obs.n,
        }

    meta["__activation_scales__"] = act_meta
    return q_sd, meta


# ═══════════════════════════════════════════════════════════════════════════════
# Technique 4 – QAT
# ═══════════════════════════════════════════════════════════════════════════════


class _QATWrapper(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self._act_scales: dict[str, float] = {}

    @torch.inference_mode()
    def calibrate(self, aug_ds, device, batch_size=512):
        observers = calibrate_activations(self.model, aug_ds, device, batch_size)
        for name, obs in observers.items():
            if obs.abs_max > 0:
                self._act_scales[name] = obs.abs_max / INT8_MAX

    def forward(self, x, aug_feats):
        # Standard forward — fake-quant noise is added at loss computation time
        # via the STE-based quantise_weights helper called by qat_finetune.
        return self.model(x, aug_feats)

    def forward_fq(self, x, aug_feats):
        """Forward pass with STE fake-quantised weights (used during QAT training).

        Strategy: inject quantisation noise additively into .data (no graph impact).
        The noise delta is detached so gradients flow straight through to the
        original leaf parameter (classical STE). .data surgery never touches the
        autograd graph, so the optimizer always sees the real leaf weights.
        """
        fq_layers = [
            m for m in self.model.modules()
            if isinstance(m, (nn.Conv1d, nn.Linear)) and m.weight is not None
        ]
        noise_map: list[tuple] = []   # (mod, noise_tensor)

        for mod in fq_layers:
            w_data = mod.weight.data  # detached view
            s = compute_symmetric_scale(w_data)
            if s <= 0 or math.isnan(s) or math.isinf(s):
                continue
            q = torch.clamp(torch.round(w_data / s), INT8_MIN, INT8_MAX) * s
            noise = (q - w_data).detach()          # quantisation rounding error
            if noise.abs().max() == 0:
                continue
            mod.weight.data = w_data + noise       # inject: effective weight = q(w)
            noise_map.append((mod, noise))

        try:
            result = self.model(x, aug_feats)
        finally:
            # Restore: remove injected noise so optimizer updates original weights
            for mod, noise in noise_map:
                mod.weight.data = mod.weight.data - noise

        return result


def qat_finetune(
    model: nn.Module,
    aug_train,
    aug_val,
    aug_cal,
    device: torch.device,
    epochs: int = 10,
    lr: float = 5e-5,
    batch_size: int = 512,
) -> nn.Module:
    """
    Fine-tune with INT8 fake-quantised weights.  More epochs / lower lr than
    INT16 because INT8 quantisation noise is much larger and the model needs
    more time to adapt.
    """
    from torch.utils.data import DataLoader

    wrapper = _QATWrapper(copy.deepcopy(model))
    wrapper.calibrate(aug_cal, device)
    wrapper.to(device)

    optimiser = torch.optim.Adam(wrapper.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)
    loss_fn = nn.L1Loss()

    train_loader = DataLoader(
        aug_train,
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
        for x, aug, y in train_loader:
            x, aug, y = x.to(device), aug.to(device), y.to(device)
            pred, _ = wrapper.forward_fq(x, aug)
            loss = loss_fn(pred, y)
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wrapper.parameters(), 1.0)
            optimiser.step()
            running += loss.item()
            n_batch += 1

        train_loss = running / max(n_batch, 1)
        scheduler.step()

        # Validation
        wrapper.eval()
        val_loss = 0.0
        n_val = 0
        val_loader = DataLoader(
            aug_val, batch_size=batch_size, shuffle=False, num_workers=0
        )
        with torch.inference_mode():
            for x, aug, y in val_loader:
                x, aug, y = x.to(device), aug.to(device), y.to(device)
                pred, _ = wrapper(x, aug)
                val_loss += loss_fn(pred, y).item()
                n_val += 1
        val_loss /= max(n_val, 1)

        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
            best_sd = copy.deepcopy(wrapper.model.state_dict())

        print(
            f"  [QAT] epoch {epoch:>2d}/{epochs}  "
            f"train_mae={train_loss:.5f}  val_mae={val_loss:.5f}"
            f"  lr={scheduler.get_last_lr()[0]:.2e}"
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
    aug_ds,
    base_ds,
    device: torch.device,
    batch_size: int = 2048,
) -> dict[str, Any]:
    from torch.utils.data import DataLoader

    model.eval().to(device)
    loader = DataLoader(aug_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    all_pred, all_y = [], []
    for x, aug, y in loader:
        pred, _ = model(x.to(device), aug.to(device))
        all_pred.append(pred.cpu().numpy())
        all_y.append(y.cpu().numpy())

    pred = np.concatenate(all_pred, axis=0)
    actual = np.concatenate(all_y, axis=0)

    p_mean = float(base_ds.scaler.mean_[0])
    p_std = float(np.sqrt(base_ds.scaler.var_[0]))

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


def _int8_to_hex(val: int) -> str:
    """Two's complement 8-bit value → 2-char hex string."""
    return f"{val & 0xFF:02x}"


def export_weights_hex(meta: dict[str, dict], out_dir: Path) -> None:
    """
    Write one .hex file per weight tensor (2-char/byte, two's complement)
    and a layer_meta.json.  Suitable for $readmemh with 8-bit memory width.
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

        q_flat = np.array(info["q_int"], dtype=np.int8).flatten()
        with open(hex_path, "w") as f:
            for v in q_flat:
                f.write(_int8_to_hex(int(v)) + "\n")

        entry = {k: v for k, v in info.items() if k != "q_int"}
        entry["hex_file"] = hex_path.name
        entry["num_values"] = len(q_flat)
        layer_meta_out[safe_name] = entry

    with open(out_dir / "layer_meta.json", "w") as f:
        json.dump(layer_meta_out, f, indent=2)
    print(f"  [export] {out_dir}")


def export_weights_bin(meta: dict[str, dict], out_dir: Path) -> None:
    """Packed int8 binary blob + index for programmatic loading."""
    out_dir.mkdir(parents=True, exist_ok=True)
    index_entries = []
    offset = 0

    bin_path = out_dir / "all_weights.bin"
    with open(bin_path, "wb") as f:
        for name, info in meta.items():
            if name.startswith("__") or "q_int" not in info:
                continue
            q_flat = np.array(info["q_int"], dtype=np.int8).flatten()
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
    results: dict[str, dict], baseline_key: str = "fp32_baseline"
) -> None:
    sep = "═" * 92
    thin = "─" * 92
    col_w = 10

    print(f"\n{sep}")
    print("  Quantisation Comparison  ·  INT8 Fixed-Point  ·  Neural (LightTCN) only")
    print(sep)

    header = (
        f"  {'Technique':<22s}  {'MAE(norm)':>{col_w}s}  {'MAE(kW)':>{col_w}s}  "
        + "  ".join(f"{n:>{col_w}s}" for n in HORIZON_NAMES)
    )

    print(f"\n{'PER-HORIZON MAE  (normalised)':─<92}")
    print(header)
    print(thin)
    for tech, res in results.items():
        row = (
            f"  {tech:<22s}  {res['mae_avg_norm']:>{col_w}.5f}  "
            f"{res['mae_avg_kw']:>{col_w}.5f}  "
            + "  ".join(f"{v:>{col_w}.5f}" for v in res["mae_per_horizon_norm"])
        )
        print(row)
    print(thin)

    if baseline_key in results:
        bl = results[baseline_key]
        print(f"\n{'DEGRADATION vs FP32  (Δ MAE kW, + = worse)':─<92}")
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
            row = (
                f"  {tech:<22s}  {avg_d:>{col_w}.5f}  {pct:>{col_w}.2f}%  "
                + "  ".join(f"{v:>{col_w}.5f}" for v in d_kw)
            )
            print(row)
        print(thin)

    print()


# ═══════════════════════════════════════════════════════════════════════════════
# CLI / main
# ═══════════════════════════════════════════════════════════════════════════════


ALL_TECHNIQUES = ["naive_per_tensor", "per_channel", "calibrated"]


def parse_args():
    p = argparse.ArgumentParser(
        description="Quantise LightTCN to INT8 fixed-point for FPGA deployment"
    )
    p.add_argument("run_name", nargs="?", default=None)
    p.add_argument(
        "--techniques",
        nargs="+",
        default=ALL_TECHNIQUES,
        choices=ALL_TECHNIQUES,
    )
    p.add_argument("--device", type=str, default=None)
    p.add_argument(
        "--qat_epochs",
        type=int,
        default=10,
        help="Fine-tune epochs for QAT (default: 10 – more than INT16).",
    )
    p.add_argument(
        "--qat_lr",
        type=float,
        default=5e-5,
        help="Learning rate for QAT fine-tuning (default: 5e-5).",
    )
    p.add_argument("--num_samples", type=int, default=100_000)
    p.add_argument("--cal_frac", type=float, default=0.05)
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

    from models.tcn_aug import HybridForecaster, LightTCN, AugFeatureBuilder
    from train_aug import AugDataset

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

    # ── Build augmented features ──────────────────────────────────────────────
    print("[data]  Building aug features …")
    feat_builder = AugFeatureBuilder(ds, verbose=True)
    all_aug_feats = feat_builder.build(np.arange(n_valid))
    print(f"[data]  aug_feats shape: {all_aug_feats.shape}")

    # ── Replicate train/val split ─────────────────────────────────────────────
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
        f"[split] train={len(train_idx):,}  val={len(val_idx):,}  cal={len(cal_idx):,}"
    )

    # ── Wrap splits in AugDataset ────────────────────────────────────────────
    from torch.utils.data import Subset

    aug_ds_train = AugDataset(Subset(ds, train_idx), all_aug_feats, train_idx)
    aug_ds_val = AugDataset(Subset(ds, val_idx), all_aug_feats, val_idx)
    aug_ds_cal = AugDataset(Subset(ds, cal_idx), all_aug_feats, cal_idx)

    # ── FP32 baseline ─────────────────────────────────────────────────────────
    print("\n[eval]  FP32 baseline …")
    results: dict[str, dict] = {}
    results["fp32_baseline"] = evaluate_neural(fp32_model, aug_ds_val, ds, device)
    print(
        f"  MAE(norm)={results['fp32_baseline']['mae_avg_norm']:.5f}  "
        f"MAE(kW)={results['fp32_baseline']['mae_avg_kw']:.5f}"
    )

    quant_root = run_dir / "quantised_int8"

    # ── Technique 1: naive per-tensor ─────────────────────────────────────────
    if "naive_per_tensor" in args.techniques:
        print("\n" + "─" * 70)
        print("[quant] Technique 1/4 : naive_per_tensor  (INT8)")
        print("─" * 70)
        t0 = time.time()
        q_sd, meta = quantise_naive_per_tensor(fp32_sd)
        model_q = LightTCN.from_config(fp32_model.get_config())
        model_q.load_state_dict(q_sd)
        model_q.eval().to(device)
        res = evaluate_neural(model_q, aug_ds_val, ds, device)
        results["naive_per_tensor"] = res
        out_dir = quant_root / "naive_per_tensor"
        export_weights_hex(meta, out_dir)
        export_weights_bin(meta, out_dir)
        with open(out_dir / "eval_results.json", "w") as f:
            json.dump(res, f, indent=2)
        print(
            f"  MAE(norm)={res['mae_avg_norm']:.5f}  MAE(kW)={res['mae_avg_kw']:.5f}  ({time.time()-t0:.1f}s)"
        )

    # ── Technique 2: per-channel ──────────────────────────────────────────────
    if "per_channel" in args.techniques:
        print("\n" + "─" * 70)
        print("[quant] Technique 2/4 : per_channel  (INT8)")
        print("─" * 70)
        t0 = time.time()
        q_sd, meta = quantise_per_channel_ptq(fp32_sd)
        model_q = LightTCN.from_config(fp32_model.get_config())
        model_q.load_state_dict(q_sd)
        model_q.eval().to(device)
        res = evaluate_neural(model_q, aug_ds_val, ds, device)
        results["per_channel"] = res
        out_dir = quant_root / "per_channel"
        export_weights_hex(meta, out_dir)
        export_weights_bin(meta, out_dir)
        with open(out_dir / "eval_results.json", "w") as f:
            json.dump(res, f, indent=2)
        print(
            f"  MAE(norm)={res['mae_avg_norm']:.5f}  MAE(kW)={res['mae_avg_kw']:.5f}  ({time.time()-t0:.1f}s)"
        )

    # ── Technique 3: calibrated ───────────────────────────────────────────────
    if "calibrated" in args.techniques:
        print("\n" + "─" * 70)
        print(
            "[quant] Technique 3/4 : calibrated  (INT8, weight per-channel + act ranges)"
        )
        print("─" * 70)
        t0 = time.time()
        print("  Calibrating activation ranges …")
        observers = calibrate_activations(fp32_model, aug_ds_cal, device)
        print(f"  Observed {len(observers)} activation points")
        q_sd, meta = quantise_calibrated(fp32_sd, observers)
        model_q = LightTCN.from_config(fp32_model.get_config())
        model_q.load_state_dict(q_sd)
        model_q.eval().to(device)
        res = evaluate_neural(model_q, aug_ds_val, ds, device)
        results["calibrated"] = res
        out_dir = quant_root / "calibrated"
        export_weights_hex(meta, out_dir)
        export_weights_bin(meta, out_dir)
        with open(out_dir / "eval_results.json", "w") as f:
            json.dump(res, f, indent=2)
        print(
            f"  MAE(norm)={res['mae_avg_norm']:.5f}  MAE(kW)={res['mae_avg_kw']:.5f}  ({time.time()-t0:.1f}s)"
        )

    # ── Technique 4: QAT ─────────────────────────────────────────────────────
    if "qat" in args.techniques:
        print("\n" + "─" * 70)
        print(
            f"[quant] Technique 4/4 : QAT  (INT8, {args.qat_epochs} epochs, lr={args.qat_lr})"
        )
        print("─" * 70)
        t0 = time.time()
        qat_model = qat_finetune(
            fp32_model,
            aug_ds_train,
            aug_ds_val,
            aug_ds_cal,
            device,
            epochs=args.qat_epochs,
            lr=args.qat_lr,
            batch_size=512,
        )
        qat_sd = qat_model.state_dict()
        q_sd, meta = quantise_per_channel_ptq(qat_sd)
        model_final = LightTCN.from_config(fp32_model.get_config())
        model_final.load_state_dict(q_sd)
        model_final.eval().to(device)
        res = evaluate_neural(model_final, aug_ds_val, ds, device)
        results["qat"] = res
        out_dir = quant_root / "qat"
        export_weights_hex(meta, out_dir)
        export_weights_bin(meta, out_dir)
        with open(out_dir / "eval_results.json", "w") as f:
            json.dump(res, f, indent=2)
        torch.save(qat_model.state_dict(), out_dir / "qat_model.pth")
        print(
            f"  MAE(norm)={res['mae_avg_norm']:.5f}  MAE(kW)={res['mae_avg_kw']:.5f}  ({time.time()-t0:.1f}s)"
        )

    # ── Summary ───────────────────────────────────────────────────────────────
    print_comparison(results)

    quant_root.mkdir(parents=True, exist_ok=True)
    combined_path = quant_root / "comparison.json"
    with open(combined_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[saved] {combined_path}")


if __name__ == "__main__":
    main()
