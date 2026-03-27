#!/usr/bin/env python3
"""gen_block_golden.py — Generate golden vectors for standalone block testbenches.

Generates input/output hex for:
  - Block 0 (temporal_block_fast): 64 inputs → 64×64 outputs
  - avg_pool: 64×64 inputs → 64 outputs

Uses the RTL's current (hardcoded) Q-format parameters so we can test
whether the RTL is functionally correct for its own parameter set.
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "tb" / "golden"))
from artifact_paths import BLOCK_EVAL_DIR, SPI_EVAL_DIR

from gen_stream_eval_vectors import (
    asr_round,
    build_stream_inputs,
    compute_aug_features,
    int_conv1d,
    int_linear,
    int_relu,
    int_residual_add,
    sat,
    twos_hex,
)


def dump_hex16(path, arr):
    """Write flat array of signed int16 as 4-digit hex."""
    lines = [twos_hex(int(v), 16) for v in arr.flatten()]
    path.write_text("\n".join(lines) + "\n")


def dump_hex32(path, arr):
    """Write flat array of signed int32 as 8-digit hex."""
    lines = [twos_hex(int(v), 32) for v in arr.flatten()]
    path.write_text("\n".join(lines) + "\n")


def main():
    npz = np.load(ROOT / "weights" / "quantized_weights" / "tcnlite_int16.npz")
    qw = {k: npz[k] for k in npz.files}
    with open(ROOT / "weights" / "quantized_weights" / "tcnlite_int16_meta.json") as f:
        meta = json.load(f)

    # ── RTL Q-format parameters (from system_top_stream.sv defaults) ──
    rtl = {
        "B0_IN_FRAC": 12,
        "B0_C1_W_FRAC": 10,
        "B0_C1_OUT_FRAC": 8,
        "B0_C2_W_FRAC": 15,
        "B0_C2_OUT_FRAC": 9,
        "B0_SK_W_FRAC": 13,
        "B0_SK_OUT_FRAC": 10,
        "B0_RES_A_SHIFT": -1,
        "B0_RES_B_SHIFT": 0,
        "B1_IN_FRAC": 10,
        "B1_C1_W_FRAC": 14,
        "B1_C1_OUT_FRAC": 9,
        "B1_C2_W_FRAC": 15,
        "B1_C2_OUT_FRAC": 10,
        "B1_RES_A_SHIFT": -1,
        "B1_RES_B_SHIFT": -1,
        "B2_IN_FRAC": 11,
        "B2_C1_W_FRAC": 14,
        "B2_C1_OUT_FRAC": 9,
        "B2_C2_W_FRAC": 15,
        "B2_C2_OUT_FRAC": 10,
        "B2_RES_A_SHIFT": -2,
        "B2_RES_B_SHIFT": -1,
        "POOL_IN_FRAC": 12,
        "POOL_OUT_FRAC": 15,
    }

    # ── Build input window (seed=42, checkpoint=63) ───────────────────
    samples, timestamps, ts_fields = build_stream_inputs(180, 42)
    ring = np.zeros(64, dtype=np.int64)
    head = 0
    for i in range(64):
        ring[head] = int(samples[i])
        head = (head + 1) % 64
    window = np.array([ring[(head + j) % 64] for j in range(64)], dtype=np.int64)

    print(
        f"Input window: min={window.min()}, max={window.max()}, first 5: {window[:5].tolist()}"
    )

    # ── Output directory ──────────────────────────────────────────────
    out = BLOCK_EVAL_DIR
    out.mkdir(parents=True, exist_ok=True)

    # ================================================================
    # BLOCK 0: temporal_block_fast (C_IN=1, C_OUT=64, K=3, D=1)
    # ================================================================
    print("\n=== Block 0 ===")
    bits = 16
    x_int = window[np.newaxis, np.newaxis, :].astype(np.int64)  # (1, 1, 64)
    cur_frac = rtl["B0_IN_FRAC"]

    # Skip conv (K=1, C_IN=1 → C_OUT=64)
    skip_wf = rtl["B0_SK_W_FRAC"]
    skip_af = rtl["B0_SK_OUT_FRAC"]
    residual = int_conv1d(
        x_int,
        qw["tcn.b0.skip.weight"],
        qw["tcn.b0.skip.bias"],
        1,
        cur_frac,
        skip_wf,
        skip_af,
        bits,
    )
    skip_frac = skip_af

    # Conv1 (C_IN=1 → C_OUT=64, K=3, D=1)
    c1_wf = rtl["B0_C1_W_FRAC"]
    c1_af = rtl["B0_C1_OUT_FRAC"]
    c1_out = int_conv1d(
        x_int,
        qw["tcn.b0.conv1.weight"],
        qw["tcn.b0.conv1.bias"],
        1,
        cur_frac,
        c1_wf,
        c1_af,
        bits,
    )
    c1_out = int_relu(c1_out)

    # Conv2 (C_OUT=64 → 64, K=3, D=1)
    c2_wf = rtl["B0_C2_W_FRAC"]
    c2_af = rtl["B0_C2_OUT_FRAC"]
    c2_out = int_conv1d(
        c1_out,
        qw["tcn.b0.conv2.weight"],
        qw["tcn.b0.conv2.bias"],
        1,
        c1_af,
        c2_wf,
        c2_af,
        bits,
    )

    # Residual add (using RTL shift parameters directly)
    t = min(c2_out.shape[-1], residual.shape[-1])
    a = c2_out[..., :t].astype(np.int64)
    b = residual[..., :t].astype(np.int64)
    ra_shift = rtl["B0_RES_A_SHIFT"]
    rb_shift = rtl["B0_RES_B_SHIFT"]
    if ra_shift > 0:
        a64 = asr_round(a, ra_shift)
    elif ra_shift < 0:
        a64 = a << (-ra_shift)
    else:
        a64 = a
    if rb_shift > 0:
        b64 = asr_round(b, rb_shift)
    elif rb_shift < 0:
        b64 = b << (-rb_shift)
    else:
        b64 = b
    block0_out = np.maximum(sat(a64 + b64, bits), 0)  # relu

    print(f"  Skip: shape={residual.shape}, non-zero={np.count_nonzero(residual)}")
    print(f"  Conv1 (relu): shape={c1_out.shape}, non-zero={np.count_nonzero(c1_out)}")
    print(f"  Conv2: shape={c2_out.shape}, non-zero={np.count_nonzero(c2_out)}")
    print(
        f"  Block0 out: shape={block0_out.shape}, non-zero={np.count_nonzero(block0_out)}"
    )
    print(
        f"    min={block0_out.min()}, max={block0_out.max()}, mean={block0_out.mean():.1f}"
    )

    # Dump: input as 64 values, output as 64×64 channel-major per timestep
    # RTL emits y_data[0..63] at each y_valid — that's all 64 channels at time t
    # So expected output order: t0_ch0, t0_ch1, ..., t0_ch63, t1_ch0, ...
    dump_hex16(out / "b0_input.hex", window)
    # block0_out is (1, 64, 64) = (batch, channels, time)
    # RTL emits per timestep: y_data[0..63] = channels 0..63 at time t
    # So flatten as: for each t, dump channels 0..63
    b0_flat = block0_out[0].T.flatten()  # (64, 64).T → (time, channels) → flat
    dump_hex16(out / "b0_expected.hex", b0_flat)
    print(f"  Wrote b0_input.hex ({window.size} values)")
    print(f"  Wrote b0_expected.hex ({b0_flat.size} values)")

    # Also dump per-timestep first-8 channels for quick visual check
    print(f"  t=0 ch0..7: {block0_out[0, :8, 0].tolist()}")
    print(f"  t=1 ch0..7: {block0_out[0, :8, 1].tolist()}")
    print(f"  t=63 ch0..7: {block0_out[0, :8, 63].tolist()}")

    # ================================================================
    # BLOCK 1 (identity skip, C_IN=C_OUT=64, K=3, D=2)
    # ================================================================
    print("\n=== Block 1 ===")
    x_int = block0_out  # (1, 64, 64)
    cur_frac = rtl["B1_IN_FRAC"]  # = 10 (equals B0 out frac)

    # No skip projection — identity
    skip_frac = cur_frac

    c1_wf = rtl["B1_C1_W_FRAC"]
    c1_af = rtl["B1_C1_OUT_FRAC"]
    c1_out = int_conv1d(
        x_int,
        qw["tcn.b1.conv1.weight"],
        qw["tcn.b1.conv1.bias"],
        2,
        cur_frac,
        c1_wf,
        c1_af,
        bits,
    )
    c1_out = int_relu(c1_out)

    c2_wf = rtl["B1_C2_W_FRAC"]
    c2_af = rtl["B1_C2_OUT_FRAC"]
    c2_out = int_conv1d(
        c1_out,
        qw["tcn.b1.conv2.weight"],
        qw["tcn.b1.conv2.bias"],
        2,
        c1_af,
        c2_wf,
        c2_af,
        bits,
    )

    t = min(c2_out.shape[-1], x_int.shape[-1])
    a = c2_out[..., :t].astype(np.int64)
    b = x_int[..., :t].astype(np.int64)
    ra_shift = rtl["B1_RES_A_SHIFT"]
    rb_shift = rtl["B1_RES_B_SHIFT"]
    if ra_shift > 0:
        a64 = asr_round(a, ra_shift)
    elif ra_shift < 0:
        a64 = a << (-ra_shift)
    else:
        a64 = a
    if rb_shift > 0:
        b64 = asr_round(b, rb_shift)
    elif rb_shift < 0:
        b64 = b << (-rb_shift)
    else:
        b64 = b
    block1_out = np.maximum(sat(a64 + b64, bits), 0)

    print(
        f"  Block1 out: shape={block1_out.shape}, non-zero={np.count_nonzero(block1_out)}"
    )
    print(
        f"    min={block1_out.min()}, max={block1_out.max()}, mean={block1_out.mean():.1f}"
    )

    # ================================================================
    # BLOCK 2 (identity skip, C_IN=C_OUT=64, K=3, D=4)
    # ================================================================
    print("\n=== Block 2 ===")
    x_int = block1_out
    cur_frac = rtl["B2_IN_FRAC"]

    c1_wf = rtl["B2_C1_W_FRAC"]
    c1_af = rtl["B2_C1_OUT_FRAC"]
    c1_out = int_conv1d(
        x_int,
        qw["tcn.b2.conv1.weight"],
        qw["tcn.b2.conv1.bias"],
        4,
        cur_frac,
        c1_wf,
        c1_af,
        bits,
    )
    c1_out = int_relu(c1_out)

    c2_wf = rtl["B2_C2_W_FRAC"]
    c2_af = rtl["B2_C2_OUT_FRAC"]
    c2_out = int_conv1d(
        c1_out,
        qw["tcn.b2.conv2.weight"],
        qw["tcn.b2.conv2.bias"],
        4,
        c1_af,
        c2_wf,
        c2_af,
        bits,
    )

    t = min(c2_out.shape[-1], x_int.shape[-1])
    a = c2_out[..., :t].astype(np.int64)
    b = x_int[..., :t].astype(np.int64)
    ra_shift = rtl["B2_RES_A_SHIFT"]
    rb_shift = rtl["B2_RES_B_SHIFT"]
    if ra_shift > 0:
        a64 = asr_round(a, ra_shift)
    elif ra_shift < 0:
        a64 = a << (-ra_shift)
    else:
        a64 = a
    if rb_shift > 0:
        b64 = asr_round(b, rb_shift)
    elif rb_shift < 0:
        b64 = b << (-rb_shift)
    else:
        b64 = b
    block2_out = np.maximum(sat(a64 + b64, bits), 0)

    print(
        f"  Block2 out: shape={block2_out.shape}, non-zero={np.count_nonzero(block2_out)}"
    )
    print(
        f"    min={block2_out.min()}, max={block2_out.max()}, mean={block2_out.mean():.1f}"
    )

    # ================================================================
    # AVG POOL
    # ================================================================
    print("\n=== Avg Pool ===")
    pool_in_frac = rtl["POOL_IN_FRAC"]
    pool_out_frac = rtl["POOL_OUT_FRAC"]
    length = block2_out.shape[-1]  # = 64
    recip = ((1 << 16) + length - 1) // length
    s = block2_out.astype(np.int64).sum(axis=-1)  # (1, 64)
    pool_raw = (s * recip) >> 16
    shift = pool_in_frac - pool_out_frac
    if shift > 0:
        pool_out = sat(asr_round(pool_raw, shift), bits)
    elif shift < 0:
        pool_out = sat(pool_raw << (-shift), bits)
    else:
        pool_out = sat(pool_raw, bits)

    print(f"  Pool in frac={pool_in_frac}, out frac={pool_out_frac}, shift={shift}")
    print(f"  Pool out: non-zero={np.count_nonzero(pool_out)}/{pool_out.size}")
    print(f"    values: {pool_out[0, :8].tolist()} ...")

    # Dump pool input (= block2 output) and expected pool output
    # Pool input: 64 timesteps × 64 channels, fed per timestep
    pool_in_flat = block2_out[0].T.flatten()  # (time, channels) flat
    dump_hex16(out / "pool_input.hex", pool_in_flat)
    dump_hex16(out / "pool_expected.hex", pool_out[0].flatten())
    print(f"  Wrote pool_input.hex ({pool_in_flat.size} values)")
    print(f"  Wrote pool_expected.hex ({pool_out.size} values)")

    # Also copy weight hex files to block_eval for standalone TBs
    import shutil

    spi_eval = SPI_EVAL_DIR
    for name in [
        "b0_c1_w.hex",
        "b0_c1_b.hex",
        "b0_c2_w.hex",
        "b0_c2_b.hex",
        "b0_sk_w.hex",
        "b0_sk_b.hex",
    ]:
        src = spi_eval / name
        if src.exists():
            shutil.copy2(src, out / name)
    print(f"\n  Copied weight hex files to {out}")


if __name__ == "__main__":
    main()
