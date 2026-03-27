"""Verify quantized weight files have correct integer dtypes and ranges.

Usage:
    python -m src.quantization.verify_weights [--bits 16]
"""

import argparse
import json
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent.parent
WEIGHTS_DIR = _ROOT / "weights" / "quantized_weights"


def verify(bits: int = 16):
    label = f"int{bits}"
    npz_path = WEIGHTS_DIR / f"tcnlite_{label}.npz"
    meta_path = WEIGHTS_DIR / f"tcnlite_{label}_meta.json"

    assert npz_path.exists(), f"Not found: {npz_path}"
    assert meta_path.exists(), f"Not found: {meta_path}"

    d = np.load(str(npz_path))
    with open(meta_path) as f:
        meta = json.load(f)

    w_dtype = np.int8 if bits == 8 else np.int16

    # ── Weight / bias arrays ──────────────────────────────────────────
    print(f"=== {label.upper()} weight arrays ===")
    for k in sorted(d.keys()):
        arr = d[k]
        print(
            f"  {k:30s}  dtype={str(arr.dtype):6s}  "
            f"shape={str(arr.shape):20s}  range=[{arr.min()}, {arr.max()}]"
        )

    # ── Dtype assertions ──────────────────────────────────────────────
    print(f"\n=== Dtype verification ===")
    all_int = all("int" in str(d[k].dtype) for k in d.keys())
    print(f"All arrays are integer-typed: {all_int}")

    for k in d.keys():
        if "weight" in k:
            assert d[k].dtype == w_dtype, f"{k} expected {w_dtype}, got {d[k].dtype}"
        elif "bias" in k:
            assert d[k].dtype == np.int32, f"{k} expected int32, got {d[k].dtype}"
    print("All dtype assertions passed.")

    # ── Meta frac_bits ────────────────────────────────────────────────
    print(f"\n=== {label.upper()} meta (frac_bits) ===")
    for k, v in sorted(meta.items()):
        print(f"  {k:30s}  {v}")
        for kk, vv in v.items():
            assert isinstance(vv, int), f"{k}.{kk} is not int: {type(vv)}"
    print("All meta values are integers.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bits", type=int, default=16, choices=[8, 16])
    args = parser.parse_args()
    verify(args.bits)
