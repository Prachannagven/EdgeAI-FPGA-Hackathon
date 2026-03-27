#!/usr/bin/env python3
"""debug_params.py — Compare RTL Q-format parameters vs Python meta.json.

Prints every parameter side-by-side and flags mismatches.
Also computes the actual shift values each one would use.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

meta_path = ROOT / "weights" / "quantized_weights" / "tcnlite_int16_meta.json"
with open(meta_path) as f:
    scales = json.load(f)

# ── RTL parameters from system_top_stream.sv / inference_top.sv defaults ──
# These are the ACTUAL values used (no overrides in the chain)
rtl = {
    "B0_IN_FRAC": 12,  # ← input_tcn.a_frac_bits
    "B0_C1_W_FRAC": 10,  # ← tcn.b0.conv1.w_frac_bits
    "B0_C1_OUT_FRAC": 8,  # ← tcn.b0.conv1.a_frac_bits  (output activation frac)
    "B0_C2_W_FRAC": 15,  # ← tcn.b0.conv2.w_frac_bits
    "B0_C2_OUT_FRAC": 9,  # ← tcn.b0.conv2.a_frac_bits
    "B0_SK_W_FRAC": 13,  # ← tcn.b0.skip.w_frac_bits
    "B0_SK_OUT_FRAC": 10,  # ← tcn.b0.skip.a_frac_bits
    "B1_IN_FRAC": 10,  # ← tcn.b0.out.a_frac_bits (block 0 output = block 1 input)
    "B1_C1_W_FRAC": 14,  # ← tcn.b1.conv1.w_frac_bits
    "B1_C1_OUT_FRAC": 9,  # ← tcn.b1.conv1.a_frac_bits
    "B1_C2_W_FRAC": 15,  # ← tcn.b1.conv2.w_frac_bits
    "B1_C2_OUT_FRAC": 10,  # ← tcn.b1.conv2.a_frac_bits
    "B2_IN_FRAC": 11,  # ← tcn.b1.out.a_frac_bits (block 1 output = block 2 input)
    "B2_C1_W_FRAC": 14,  # ← tcn.b2.conv1.w_frac_bits
    "B2_C1_OUT_FRAC": 9,  # ← tcn.b2.conv1.a_frac_bits
    "B2_C2_W_FRAC": 15,  # ← tcn.b2.conv2.w_frac_bits
    "B2_C2_OUT_FRAC": 10,  # ← tcn.b2.conv2.a_frac_bits
    "POOL_IN_FRAC": 12,  # ← tcn.b2.out.a_frac_bits (block 2 output = pool input)
    "POOL_OUT_FRAC": 15,  # ← pool.a_frac_bits
    "AUG_FRAC": 11,  # ← input_aug.a_frac_bits
    "CONCAT_FRAC": 11,  # ← concat.a_frac_bits
    "FNN_L0_W_FRAC": 11,  # ← fnn.0.w_frac_bits
    "FNN_L0_OUT_FRAC": 12,  # ← fnn.0.a_frac_bits
    "FNN_L1_W_FRAC": 11,  # ← fnn.1.w_frac_bits
    "FNN_L1_OUT_FRAC": 9,  # ← fnn.1.a_frac_bits
    "FNN_L2_W_FRAC": 15,  # ← fnn.2.w_frac_bits
    "FNN_L2_OUT_FRAC": 12,  # ← fnn.2.a_frac_bits
}

# ── Python meta.json values ──
py = {
    "B0_IN_FRAC": scales["input_tcn"]["a_frac_bits"],
    "B0_C1_W_FRAC": scales["tcn.b0.conv1"]["w_frac_bits"],
    "B0_C1_OUT_FRAC": scales["tcn.b0.conv1"][
        "a_frac_bits"
    ],  # This is CONV1 OUTPUT activation
    "B0_C2_W_FRAC": scales["tcn.b0.conv2"]["w_frac_bits"],
    "B0_C2_OUT_FRAC": scales["tcn.b0.conv2"]["a_frac_bits"],  # CONV2 OUTPUT activation
    "B0_SK_W_FRAC": scales["tcn.b0.skip"]["w_frac_bits"],
    "B0_SK_OUT_FRAC": scales["tcn.b0.skip"]["a_frac_bits"],
    "B1_IN_FRAC": scales["tcn.b0.out"]["a_frac_bits"],
    "B1_C1_W_FRAC": scales["tcn.b1.conv1"]["w_frac_bits"],
    "B1_C1_OUT_FRAC": scales["tcn.b1.conv1"]["a_frac_bits"],
    "B1_C2_W_FRAC": scales["tcn.b1.conv2"]["w_frac_bits"],
    "B1_C2_OUT_FRAC": scales["tcn.b1.conv2"]["a_frac_bits"],
    "B2_IN_FRAC": scales["tcn.b1.out"]["a_frac_bits"],
    "B2_C1_W_FRAC": scales["tcn.b2.conv1"]["w_frac_bits"],
    "B2_C1_OUT_FRAC": scales["tcn.b2.conv1"]["a_frac_bits"],
    "B2_C2_W_FRAC": scales["tcn.b2.conv2"]["w_frac_bits"],
    "B2_C2_OUT_FRAC": scales["tcn.b2.conv2"]["a_frac_bits"],
    "POOL_IN_FRAC": scales["tcn.b2.out"]["a_frac_bits"],
    "POOL_OUT_FRAC": scales["pool"]["a_frac_bits"],
    "AUG_FRAC": scales["input_aug"]["a_frac_bits"],
    "CONCAT_FRAC": scales["concat"]["a_frac_bits"],
    "FNN_L0_W_FRAC": scales["fnn.0"]["w_frac_bits"],
    "FNN_L0_OUT_FRAC": scales["fnn.0"]["a_frac_bits"],
    "FNN_L1_W_FRAC": scales["fnn.1"]["w_frac_bits"],
    "FNN_L1_OUT_FRAC": scales["fnn.1"]["a_frac_bits"],
    "FNN_L2_W_FRAC": scales["fnn.2"]["w_frac_bits"],
    "FNN_L2_OUT_FRAC": scales["fnn.2"]["a_frac_bits"],
}

# ── Residual add shift params ──
# These are derived, not from meta.json directly.
# RTL: RES_A_SHIFT = c2_out_frac - block_out_frac
# RTL: RES_B_SHIFT = skip_out_frac - block_out_frac (or in_frac - block_out_frac for identity)
rtl_res = {
    "B0_RES_A_SHIFT": -1,  # from RTL
    "B0_RES_B_SHIFT": 0,  # from RTL
    "B1_RES_A_SHIFT": -1,  # from RTL
    "B1_RES_B_SHIFT": -1,  # from RTL
    "B2_RES_A_SHIFT": -2,  # from RTL
    "B2_RES_B_SHIFT": -1,  # from RTL
}

# ── What Python computes for residual shifts ──
# Block 0: res_add(c2, skip, c2_frac=8, skip_frac=9, out_frac=9)
#   a_shift = c2_frac - out_frac = 8 - 9 = -1
#   b_shift = skip_frac - out_frac = 9 - 9 = 0  ... wait, need the block output frac

# Let me trace what the Python code does:
print("=" * 70)
print("Q-FORMAT PARAMETER COMPARISON: RTL vs Python meta.json")
print("=" * 70)
print(f"{'Parameter':<25} {'RTL':>5} {'Python':>6} {'Match':>6}")
print("-" * 70)
mismatches = 0
for key in rtl:
    r = rtl[key]
    p = py[key]
    match = "OK" if r == p else "DIFF!!"
    if r != p:
        mismatches += 1
    print(f"  {key:<23} {r:>5} {p:>6} {match:>6}")

print("-" * 70)
print(f"  TOTAL MISMATCHES: {mismatches}")

# ── Compute what shifts each uses ──
print("\n" + "=" * 70)
print("SHIFT VALUE COMPARISON (in_frac + w_frac - out_frac)")
print("=" * 70)
layers = [
    ("B0.conv1", "B0_IN_FRAC", "B0_C1_W_FRAC", "B0_C1_OUT_FRAC"),
    ("B0.conv2", "B0_C1_OUT_FRAC", "B0_C2_W_FRAC", "B0_C2_OUT_FRAC"),
    ("B0.skip", "B0_IN_FRAC", "B0_SK_W_FRAC", "B0_SK_OUT_FRAC"),
    ("B1.conv1", "B1_IN_FRAC", "B1_C1_W_FRAC", "B1_C1_OUT_FRAC"),
    ("B1.conv2", "B1_C1_OUT_FRAC", "B1_C2_W_FRAC", "B1_C2_OUT_FRAC"),
    ("B2.conv1", "B2_IN_FRAC", "B2_C1_W_FRAC", "B2_C1_OUT_FRAC"),
    ("B2.conv2", "B2_C1_OUT_FRAC", "B2_C2_W_FRAC", "B2_C2_OUT_FRAC"),
    ("FNN.L0", "CONCAT_FRAC", "FNN_L0_W_FRAC", "FNN_L0_OUT_FRAC"),
    ("FNN.L1", "FNN_L0_OUT_FRAC", "FNN_L1_W_FRAC", "FNN_L1_OUT_FRAC"),
    ("FNN.L2", "FNN_L1_OUT_FRAC", "FNN_L2_W_FRAC", "FNN_L2_OUT_FRAC"),
]

print(f"{'Layer':<12} {'RTL shift':>10} {'Py shift':>10} {'Match':>6}")
print("-" * 70)
for name, in_key, w_key, out_key in layers:
    rtl_shift = rtl[in_key] + rtl[w_key] - rtl[out_key]
    py_shift = py[in_key] + py[w_key] - py[out_key]
    match = "OK" if rtl_shift == py_shift else "DIFF!!"
    print(f"  {name:<10} {rtl_shift:>10} {py_shift:>10} {match:>6}")

# ── Pool shift ──
print(f"\nPool:")
rtl_pool_shift = rtl["POOL_IN_FRAC"] - rtl["POOL_OUT_FRAC"]
py_pool_shift = py["POOL_IN_FRAC"] - py["POOL_OUT_FRAC"]
print(
    f"  POOL_IN_FRAC - POOL_OUT_FRAC: RTL={rtl_pool_shift}, Py={py_pool_shift}, {'OK' if rtl_pool_shift == py_pool_shift else 'DIFF!!'}"
)

# ── Residual add shifts ──
print(f"\nResidual add:")
# Block 0: RES_A = c2_out - block_out, RES_B = skip_out - block_out
# block_out frac = tcn.b0.out
b0_out = scales["tcn.b0.out"]["a_frac_bits"]
b0_res_a = scales["tcn.b0.conv2"]["a_frac_bits"] - b0_out  # c2_out_frac - out_frac
b0_res_b = scales["tcn.b0.skip"]["a_frac_bits"] - b0_out  # skip_out_frac - out_frac
print(
    f"  B0: a_shift(c2-out)={b0_res_a} RTL={rtl_res['B0_RES_A_SHIFT']} {'OK' if b0_res_a == rtl_res['B0_RES_A_SHIFT'] else 'DIFF!!'}"
)
print(
    f"  B0: b_shift(sk-out)={b0_res_b} RTL={rtl_res['B0_RES_B_SHIFT']} {'OK' if b0_res_b == rtl_res['B0_RES_B_SHIFT'] else 'DIFF!!'}"
)

b1_out = scales["tcn.b1.out"]["a_frac_bits"]
b1_res_a = scales["tcn.b1.conv2"]["a_frac_bits"] - b1_out
b1_res_b = (
    scales["tcn.b0.out"]["a_frac_bits"] - b1_out
)  # identity skip: input frac = block 0 output frac
print(
    f"  B1: a_shift(c2-out)={b1_res_a} RTL={rtl_res['B1_RES_A_SHIFT']} {'OK' if b1_res_a == rtl_res['B1_RES_A_SHIFT'] else 'DIFF!!'}"
)
print(
    f"  B1: b_shift(id-out)={b1_res_b} RTL={rtl_res['B1_RES_B_SHIFT']} {'OK' if b1_res_b == rtl_res['B1_RES_B_SHIFT'] else 'DIFF!!'}"
)

b2_out = scales["tcn.b2.out"]["a_frac_bits"]
b2_res_a = scales["tcn.b2.conv2"]["a_frac_bits"] - b2_out
b2_res_b = (
    scales["tcn.b1.out"]["a_frac_bits"] - b2_out
)  # identity skip: input frac = block 1 output frac
print(
    f"  B2: a_shift(c2-out)={b2_res_a} RTL={rtl_res['B2_RES_A_SHIFT']} {'OK' if b2_res_a == rtl_res['B2_RES_A_SHIFT'] else 'DIFF!!'}"
)
print(
    f"  B2: b_shift(id-out)={b2_res_b} RTL={rtl_res['B2_RES_B_SHIFT']} {'OK' if b2_res_b == rtl_res['B2_RES_B_SHIFT'] else 'DIFF!!'}"
)

# ── The key question: what does the aug_feature_compute pass as input frac? ──
print(f"\n" + "=" * 70)
print("INPUT FRAC ANALYSIS")
print("=" * 70)
print(f"  Python input_tcn.a_frac_bits = {scales['input_tcn']['a_frac_bits']}")
print(f"  RTL B0_IN_FRAC = {rtl['B0_IN_FRAC']}")
print(
    f"  MISMATCH: RTL thinks input is Q{rtl['B0_IN_FRAC']} but data is Q{scales['input_tcn']['a_frac_bits']}"
)
print(
    f"  Effect: RTL conv1 shift = {rtl['B0_IN_FRAC']}+{rtl['B0_C1_W_FRAC']}-{rtl['B0_C1_OUT_FRAC']} = {rtl['B0_IN_FRAC']+rtl['B0_C1_W_FRAC']-rtl['B0_C1_OUT_FRAC']}"
)
print(
    f"  Python conv1 shift = {py['B0_IN_FRAC']}+{py['B0_C1_W_FRAC']}-{py['B0_C1_OUT_FRAC']} = {py['B0_IN_FRAC']+py['B0_C1_W_FRAC']-py['B0_C1_OUT_FRAC']}"
)
print(f"  RTL shifts 1 more bit = divides block 0 conv1 output by 2x")
print(f"")
print(f"  Python POOL_IN_FRAC (= b2.out) = {scales['tcn.b2.out']['a_frac_bits']}")
print(f"  RTL POOL_IN_FRAC = {rtl['POOL_IN_FRAC']}")
print(
    f"  MISMATCH: RTL pool shift = {rtl['POOL_IN_FRAC']}-{rtl['POOL_OUT_FRAC']} = {rtl['POOL_IN_FRAC']-rtl['POOL_OUT_FRAC']}"
)
print(
    f"  Python pool shift = {py['POOL_IN_FRAC']}-{py['POOL_OUT_FRAC']} = {py['POOL_IN_FRAC']-py['POOL_OUT_FRAC']}"
)
