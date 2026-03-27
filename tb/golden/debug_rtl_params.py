#!/usr/bin/env python3
"""debug_rtl_params.py — Run integer forward with RTL's Q-format params to reproduce RTL output.

If the output matches the RTL simulation, the root cause is parameter mismatch.
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "tb" / "golden"))

from gen_stream_eval_vectors import (
    asr_round,
    build_stream_inputs,
    compute_aug_features,
    int_conv1d,
    int_linear,
    int_relu,
    int_residual_add,
    sat,
)


def int_avg_pool_custom(x_int, length, in_frac, out_frac, bits):
    """Same as gen_stream_eval_vectors.int_avg_pool."""
    s = x_int.astype(np.int64).sum(axis=-1)
    recip = ((1 << 16) + length - 1) // length
    out = (s * recip) >> 16
    shift = in_frac - out_frac
    if shift > 0:
        out = asr_round(out, shift)
    elif shift < 0:
        out = out << (-shift)
    return sat(out, bits)


def run_with_params(qweights, scales_py, scales_rtl, window, aug, label):
    """Run integer forward pass using given scale parameters."""
    bits = 16
    x_int = window[np.newaxis, np.newaxis, :].astype(np.int64)
    x_aug = aug[np.newaxis, :].astype(np.int64)

    # Use RTL params where specified, Python params where not
    s = scales_rtl

    cur_frac = s["input_tcn"]
    aug_frac = s["input_aug"]

    print(f"\n{'='*60}")
    print(f"INTEGER FORWARD WITH {label} PARAMS")
    print(f"{'='*60}")

    for i in range(3):
        p = f"tcn.b{i}"
        d = 2**i

        if f"{p}.skip.weight" in qweights:
            skip_wf = s[f"{p}.skip.w"]
            skip_af = s[f"{p}.skip.a"]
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
        else:
            residual = x_int
            skip_frac = cur_frac

        c1_wf = s[f"{p}.conv1.w"]
        c1_af = s[f"{p}.conv1.a"]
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
        x_int = int_relu(x_int)

        c2_wf = s[f"{p}.conv2.w"]
        c2_af = s[f"{p}.conv2.a"]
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

        t = min(x_int.shape[-1], residual.shape[-1])
        out_frac = s[f"{p}.out"]
        x_int = int_residual_add(
            x_int[..., :t], residual[..., :t], c2_af, skip_frac, out_frac, bits
        )
        x_int = int_relu(x_int)
        cur_frac = out_frac

        arr = x_int[0].flatten()
        nz = np.count_nonzero(arr)
        print(
            f"  Block {i}: non-zero={nz}/{len(arr)}, min={arr.min()}, max={arr.max()}, mean={arr.mean():.1f}"
        )

    pool_in_frac = s["pool.in"]
    pool_out_frac = s["pool.out"]

    # IMPORTANT: The pool input frac is whatever cur_frac is (block 2 output).
    # But the RTL has a separate POOL_IN_FRAC parameter.
    # The RTL uses POOL_IN_FRAC, not the actual cur_frac from block 2.
    # If POOL_IN_FRAC != cur_frac (b2.out), the pool shift will be wrong.
    print(
        f"\n  Pool: cur_frac(b2.out)={cur_frac}, pool_in_frac={pool_in_frac}, pool_out_frac={pool_out_frac}"
    )
    x_pool = int_avg_pool_custom(
        x_int, x_int.shape[-1], pool_in_frac, pool_out_frac, bits
    )

    arr = x_pool[0].flatten()
    nz = np.count_nonzero(arr)
    print(f"  Pool: non-zero={nz}/{len(arr)}, min={arr.min()}, max={arr.max()}")
    cur_frac = pool_out_frac

    # Concat
    concat_frac = s["concat"]
    pool_shift = cur_frac - concat_frac
    if pool_shift > 0:
        tcn_part = sat(asr_round(x_pool, pool_shift), bits)
    elif pool_shift < 0:
        tcn_part = sat(x_pool.astype(np.int64) << (-pool_shift), bits)
    else:
        tcn_part = x_pool

    aug_shift = aug_frac - concat_frac
    if aug_shift > 0:
        aug_part = sat(asr_round(x_aug, aug_shift), bits)
    elif aug_shift < 0:
        aug_part = sat(x_aug.astype(np.int64) << (-aug_shift), bits)
    else:
        aug_part = x_aug

    x_int = np.concatenate([tcn_part, aug_part], axis=-1)
    cur_frac = concat_frac

    for j, name in enumerate(["fnn.0", "fnn.1", "fnn.2"]):
        w_frac = s[f"{name}.w"]
        a_frac = s[f"{name}.a"]
        x_int = int_linear(
            x_int,
            qweights[f"{name}.weight"],
            qweights[f"{name}.bias"],
            cur_frac,
            w_frac,
            a_frac,
            bits,
        )
        if j < 2:
            x_int = int_relu(x_int)
        cur_frac = a_frac

    y = x_int[0].astype(np.int64)
    print(f"\n  Final output: {[int(v) for v in y]}")
    return y


def main():
    npz = np.load(ROOT / "weights" / "quantized_weights" / "tcnlite_int16.npz")
    qweights = {k: npz[k] for k in npz.files}
    with open(ROOT / "weights" / "quantized_weights" / "tcnlite_int16_meta.json") as f:
        meta = json.load(f)

    # Build Python params (flat dict)
    py_params = {
        "input_tcn": meta["input_tcn"]["a_frac_bits"],
        "input_aug": meta["input_aug"]["a_frac_bits"],
        "tcn.b0.conv1.w": meta["tcn.b0.conv1"]["w_frac_bits"],
        "tcn.b0.conv1.a": meta["tcn.b0.conv1"]["a_frac_bits"],
        "tcn.b0.conv2.w": meta["tcn.b0.conv2"]["w_frac_bits"],
        "tcn.b0.conv2.a": meta["tcn.b0.conv2"]["a_frac_bits"],
        "tcn.b0.skip.w": meta["tcn.b0.skip"]["w_frac_bits"],
        "tcn.b0.skip.a": meta["tcn.b0.skip"]["a_frac_bits"],
        "tcn.b0.out": meta["tcn.b0.out"]["a_frac_bits"],
        "tcn.b1.conv1.w": meta["tcn.b1.conv1"]["w_frac_bits"],
        "tcn.b1.conv1.a": meta["tcn.b1.conv1"]["a_frac_bits"],
        "tcn.b1.conv2.w": meta["tcn.b1.conv2"]["w_frac_bits"],
        "tcn.b1.conv2.a": meta["tcn.b1.conv2"]["a_frac_bits"],
        "tcn.b1.out": meta["tcn.b1.out"]["a_frac_bits"],
        "tcn.b2.conv1.w": meta["tcn.b2.conv1"]["w_frac_bits"],
        "tcn.b2.conv1.a": meta["tcn.b2.conv1"]["a_frac_bits"],
        "tcn.b2.conv2.w": meta["tcn.b2.conv2"]["w_frac_bits"],
        "tcn.b2.conv2.a": meta["tcn.b2.conv2"]["a_frac_bits"],
        "tcn.b2.out": meta["tcn.b2.out"]["a_frac_bits"],
        "pool.in": meta["tcn.b2.out"]["a_frac_bits"],  # pool input = b2 output
        "pool.out": meta["pool"]["a_frac_bits"],
        "concat": meta["concat"]["a_frac_bits"],
        "fnn.0.w": meta["fnn.0"]["w_frac_bits"],
        "fnn.0.a": meta["fnn.0"]["a_frac_bits"],
        "fnn.1.w": meta["fnn.1"]["w_frac_bits"],
        "fnn.1.a": meta["fnn.1"]["a_frac_bits"],
        "fnn.2.w": meta["fnn.2"]["w_frac_bits"],
        "fnn.2.a": meta["fnn.2"]["a_frac_bits"],
    }

    # Build RTL params (from hardcoded defaults in system_top_stream.sv)
    rtl_params = dict(py_params)  # start with Python, override mismatches
    rtl_params["input_tcn"] = 12
    rtl_params["tcn.b0.conv1.a"] = 8
    rtl_params["tcn.b0.conv2.a"] = 9
    rtl_params["tcn.b0.skip.a"] = 10
    rtl_params["tcn.b0.out"] = (
        9  # inferred from rtl B0_RES_A_SHIFT=-1, B0_RES_B_SHIFT=0
    )
    rtl_params["tcn.b1.conv1.a"] = 9
    rtl_params["tcn.b1.conv2.a"] = 10
    rtl_params["tcn.b1.out"] = (
        10  # from B1_IN_FRAC of block 2 = 11? Actually from RTL default
    )
    rtl_params["tcn.b2.conv1.a"] = 9
    rtl_params["tcn.b2.conv2.a"] = 10
    rtl_params["tcn.b2.out"] = 10  # what RTL uses as pool input? No, POOL_IN_FRAC=12
    rtl_params["pool.in"] = 12  # RTL POOL_IN_FRAC parameter
    rtl_params["concat"] = 11
    rtl_params["fnn.0.a"] = 12
    # FNN_L1_OUT_FRAC and FNN_L2_OUT_FRAC match

    # Now I need to figure out actual B0/B1/B2 out fracs from the RTL residual shifts
    # RTL Block 0: B0_RES_A_SHIFT = c2_out_frac - block_out_frac = 9 - out = -1 => out = 10
    # Wait, RES_A_SHIFT in the RTL is a literal shift value applied to c2_val_lat.
    # The TB temporal_block_fast computes:
    #   shifted_a = c2_val <<< (-RES_A_SHIFT) if RES_A_SHIFT < 0  (left shift)
    #   shifted_a = c2_val >>> RES_A_SHIFT if RES_A_SHIFT > 0  (right shift)
    # Then y = sat16(shifted_a + shifted_b)
    # For Block 0: RES_A_SHIFT=-1 means left-shift c2 by 1 (multiply by 2)
    #   and RES_B_SHIFT=0 means no shift on skip
    # So block output frac = max(c2_frac-1, skip_frac) ... no, it's:
    #   a_aligned = c2_val * 2 (shift -1)  → in Q(c2_frac+1) = Q10
    #   b_aligned = sk_val (shift 0)       → in Q(sk_frac) = Q10
    #   sum = Q10, then relu → block output is Q10

    # Actually, for the purpose of this debug, let me just trace what the RTL
    # block output frac ACTUALLY is based on the parameter chain.
    # B0 output → feeds B1 as B1_IN_FRAC=10
    # B1 output → feeds B2 as B2_IN_FRAC=11
    # B2 output → feeds pool as POOL_IN_FRAC=12

    # So the RTL chain says: B0 out=10, B1 out=11, B2 out=12
    # But wait, B2_RES_A_SHIFT=-2, B2_RES_B_SHIFT=-1
    # c2_val is Q(B2_C2_OUT_FRAC=10)
    #   shifted_a = c2_val << 2 → Q12
    #   shifted_b = x_saved (Q(B2_IN_FRAC)=Q11) << 1 → Q12
    #   sum → Q12 → after relu → Q12  ← this is what POOL_IN_FRAC=12 expects!

    # So the RTL is self-consistent. The issue is it doesn't match meta.json.
    # Let me set the block output fracs accordingly:
    rtl_params["tcn.b0.out"] = 10  # B1_IN_FRAC
    rtl_params["tcn.b1.out"] = 11  # B2_IN_FRAC
    rtl_params["tcn.b2.out"] = 12  # POOL_IN_FRAC

    # Generate same input data
    samples, timestamps, ts_fields = build_stream_inputs(180, 42)
    ring = np.zeros(64, dtype=np.int64)
    head = 0
    cnt = 0
    p_last = 0
    delta_last = 0
    delta_prev = 0
    delta_pp = 0
    for i in range(64):
        s = int(samples[i])
        prev = p_last
        ring[head] = s
        head = (head + 1) % 64
        if cnt < 64:
            cnt += 1
        p_last = s
        delta_pp = delta_prev
        delta_prev = delta_last
        delta_last = s - prev

    window = np.array([ring[(head + j) % 64] for j in range(64)], dtype=np.int64)
    hw_p = 0
    hw_dl = 0
    hw_dp = 0
    hw_dpp = 0
    for wi in range(64):
        prev = hw_p
        hw_p = int(window[wi])
        hw_dpp = hw_dp
        hw_dp = hw_dl
        hw_dl = hw_p - prev
    aug = compute_aug_features(window, ts_fields[63], hw_p, hw_dl, hw_dpp)

    # Run with Python params
    y_py = run_with_params(qweights, meta, py_params, window, aug, "PYTHON (meta.json)")

    # Run with RTL params
    y_rtl = run_with_params(qweights, meta, rtl_params, window, aug, "RTL (hardcoded)")

    # Compare
    print(f"\n{'='*60}")
    print("COMPARISON")
    print(f"{'='*60}")
    print(f"  Python params output: {[int(v) for v in y_py]}")
    print(f"  RTL params output:    {[int(v) for v in y_rtl]}")
    print(f"  Actual RTL sim output: [2251, 2738, 3562, 4447, 5201, 5189, 5505]")
    print(f"  Diff (rtl_params - py): {[int(y_rtl[i]-y_py[i]) for i in range(7)]}")
    print(
        f"  Diff (rtl_sim - rtl_params): {[int(2251-y_rtl[0]), int(2738-y_rtl[1]), int(3562-y_rtl[2]), int(4447-y_rtl[3]), int(5201-y_rtl[4]), int(5189-y_rtl[5]), int(5505-y_rtl[6])]}"
    )


if __name__ == "__main__":
    main()
