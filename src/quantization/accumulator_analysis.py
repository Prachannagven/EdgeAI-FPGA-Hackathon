"""Compute per-layer accumulator bit-width requirements for FPGA sizing.

Reports the worst-case accumulator value and required bit-width for each
MAC layer, assuming maximum activation magnitude (Q_MAX) at every input.

Usage:
    python -m src.quantization.accumulator_analysis [--bits 16]
"""

import argparse
import math
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent.parent
WEIGHTS_DIR = _ROOT / "weights" / "quantized_weights"


def analyse(bits: int = 16):
    label = f"int{bits}"
    npz_path = WEIGHTS_DIR / f"tcnlite_{label}.npz"
    assert npz_path.exists(), f"Not found: {npz_path}"

    Q_MAX = (1 << (bits - 1)) - 1
    d = np.load(str(npz_path))

    print(f"=== Accumulator bit-width requirements ({label.upper()}) ===")
    print(f"{'Layer':<36s}  {'Terms':>5s}  {'Worst-case acc':>18s}  {'Bits':>5s}")
    print("-" * 72)

    for k in sorted(d.keys()):
        if "weight" not in k:
            continue
        w = d[k]
        bk = k.replace("weight", "bias")
        b = d[bk]

        # Number of multiply-accumulate terms per output element
        if w.ndim == 3:
            n_terms = w.shape[1] * w.shape[2]  # C_in * kernel_size
        else:
            n_terms = w.shape[1]  # D_in

        # Worst case: every input at ±Q_MAX, every weight at its observed max
        worst_mac = n_terms * Q_MAX * int(np.max(np.abs(w)))
        worst_with_bias = worst_mac + int(np.max(np.abs(b)))

        # +1 for sign bit
        bits_needed = int(math.ceil(math.log2(worst_with_bias + 1))) + 1

        print(f"  {k:<34s}  {n_terms:5d}  {worst_with_bias:18d}  {bits_needed:5d}")

    print()
    print("DSP48E1 provides a 48-bit accumulator natively.")
    print("Values ≤ 48 bits can be handled by a single cascaded DSP pair.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bits", type=int, default=16, choices=[8, 16])
    args = parser.parse_args()
    analyse(args.bits)
