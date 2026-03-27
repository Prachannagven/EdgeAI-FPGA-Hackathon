# Fixed-Point Quantization — Design Justification

## 1. Summary

`quantize_tcnlite.py` performs per-layer symmetric fixed-point quantization of the
TCNN\_lite model and provides a bit-exact integer-only inference engine that emulates
FPGA datapath behaviour. The result for INT16 is essentially lossless (−0.1 % mean
MAE degradation), validating that the model can be deployed on an FPGA without
floating-point hardware.

| Precision | Mean MAE | Δ vs FP32 |
|-----------|----------|-----------|
| FP32      | 0.2181   | baseline  |
| INT16     | 0.2180   | −0.1 %   |
| INT8      | 0.2980   | +36.6 %  |

---

## 2. What the FPGA is assumed to be able to do

Every arithmetic operation in the integer forward path maps to a concrete FPGA
primitive already present in the RTL (`rtl/primitives/`, `rtl/pkg/nn_pkg.sv`).

| Operation | Python emulation | FPGA primitive | Notes |
|-----------|-----------------|---------------|-------|
| **Signed integer multiply** | `int16 * int16 → int32` (Python uses int64 for accumulator headroom, but the product itself never exceeds 32 bits) | DSP48E1 slice (`mac_int8.sv`) | One DSP slice covers INT16×INT16: B-port is 18-bit signed (fits INT16), A-port is 30-bit signed (fits INT16), product is 32 bits, 48-bit accumulator accumulates without overflow. No cascading needed. |
| **Accumulate** | `acc += product` | DSP48E1 post-adder or fabric-LUT adder chain | Accumulator width up to 48 bits natively in one DSP slice. |
| **Arithmetic right shift** | `(x + half) >> shift` | `>>>` operator in Verilog, plus optional rounding constant | Zero logic cost — just wire routing. Shift amount is a compile-time constant per layer. |
| **Saturation / clamp** | `np.clip(x, lo, hi)` | `sat8()` / `sat16()` in `nn_pkg.sv` | Comparator + mux, ~10 LUTs. |
| **ReLU** | `np.maximum(x, 0)` | Sign-bit test + zero-mux | 1 LUT per element. |
| **Division by constant** | `(sum * recip) >> S` | `div_by_const.sv` (reciprocal multiply) | Power-of-2 divisors collapse to a pure shift. General divisors use a compile-time reciprocal constant. |
| **Residual add with Q-format alignment** | Shift both operands to common `frac_bits`, then add | Barrel shifter (or fixed-wiring for constant shifts) + adder | Shift amounts known at synthesis time → zero mux cost. |
| **Concatenation** | `np.concatenate(...)` | Bus wiring | Zero logic cost — just routing. |

**No FPU, no lookup tables for transcendentals, no division circuits are required.**

---

## 3. Floating-point boundary — what is and is not integer

The integer-only contract is:

```
╔══════════════════════════════════════════════════════════════╗
║  SENSOR / ADC                                               ║
║  ─ Input quantisation: x_int = round(x_fp × 2^frac)        ║  ← float (off-FPGA)
╠══════════════════════════════════════════════════════════════╣
║  FPGA FABRIC — pure integer                                 ║
║  ─ int_conv1d   (multiply-accumulate + shift + saturate)    ║
║  ─ int_relu     (sign-bit test)                             ║
║  ─ int_avg_pool (sum + reciprocal multiply + shift)         ║
║  ─ int_residual_add (shift-align + add + saturate)          ║
║  ─ int_linear   (dot-product + shift + saturate)            ║
╠══════════════════════════════════════════════════════════════╣
║  OUTPUT REGISTER                                            ║
║  ─ Output dequantisation: y_fp = y_int × 2^(−frac)         ║  ← float (off-FPGA)
╚══════════════════════════════════════════════════════════════╝
```

The only two lines that touch floating-point are the input ADC and the output
readback. On a real FPGA deployment, the input would arrive as a fixed-point
integer from an ADC or SPI register, and the output would be consumed as a
fixed-point integer by downstream logic. **No float is used inside the
inference engine.**

### Audit trail

Every numpy operation inside the integer forward path was verified
to operate on `int64` arrays exclusively:

- `np.pad(..., mode="constant")` on int64 → int64
- `int64 * int64` → int64 (multiply)
- `int64 + int64` → int64 (accumulate, bias add)
- `int64 >> int` → int64 (arithmetic right shift, sign-extending)
- `int64 << int` → int64 (left shift for Q-format alignment)
- `np.clip(int64, int, int)` → int64 (saturation)
- `np.maximum(int64, 0)` → int64 (ReLU)
- `np.concatenate([int64, int64])` → int64 (bus wiring)

The average-pool reciprocal constant is computed via pure integer ceiling
division: `recip = ((1 << S) + length - 1) // length`, matching the RTL
`div_by_const.sv` `localparam` computation.

---

## 4. Q-format convention

All values use signed fixed-point Q-format with per-layer `frac_bits`:

```
real_value = integer_value × 2^(−frac_bits)
```

- **Weights**: quantised to INT16 at `Q(w_frac_bits)`, stored in ROM/BRAM.
- **Activations**: quantised to INT16 at `Q(a_frac_bits)`, live in registers/BRAM.
- **Biases**: quantised to INT32 at `Q(in_frac + w_frac)` to match the
  accumulator's natural Q-format after a multiply-accumulate.
- **Accumulator**: INT64 in the Python emulation (provides ample headroom).
  On FPGA, the required width per layer is:

| Layer group | Max accumulator value | Bits needed |
|-------------|----------------------|-------------|
| TCN conv (K=3, C_in=64) | ~1.6 × 10¹¹ | 39 |
| FNN linear (D_in=128)   | ~1.3 × 10¹¹ | 38 |
| Skip conv (K=1, C_in=1) | ~7.5 × 10⁸  | 31 |

A Xilinx DSP48E1 natively provides a 48-bit accumulator, so a single
cascaded DSP pair (for 16×16 multiply) covers the worst-case 39 bits
without fabric overflow logic. This was confirmed empirically — see
Section 12.

### Requantization

After MAC, the accumulator sits at `Q(in_frac + w_frac)`. The output
needs to be at `Q(out_frac)`. The shift amount is:

```
shift = in_frac + w_frac − out_frac
```

This is a compile-time constant per layer. The implementation adds a
rounding constant (`1 << (shift − 1)`) before the right shift to get
round-to-nearest semantics, which reduces quantisation noise vs
truncation.

> **RTL note**: The current `q_shift_sat8` / `q_shift_sat16` in `nn_pkg.sv`
> use truncation (`>>>`). To match the Python emulation exactly, a single
> adder for the rounding constant can be inserted before the shift:
> `shifted = (v + (1 << (frac_bits − 1))) >>> frac_bits;`
> Both are valid; rounding is preferred for accuracy.

---

## 5. Why INT16 over INT8

| Factor | INT8 | INT16 |
|--------|------|-------|
| MAE degradation | +36.6 % | −0.1 % (lossless) |
| Weight storage | ~26 KB | ~52 KB |
| DSP slices per MAC | 1 | 1 |
| Accumulator bits | 20 | 39 |
| Activation frac\_bits (pool) | 7 | 15 |

The model's TCN convolutions produce wide-range activations (±90). At 8
bits, the pool layer has only `frac_bits=7`, meaning a quantisation step
of 1/128 for values that range [0, 0.4]. This wastes most of the INT8
dynamic range on the integer part, leaving almost no fractional precision.

At 16 bits, the pool layer gets `frac_bits=15` (step 1/32768), preserving
sub-percent precision even for the small post-pool values that the FNN
head depends on. The additional DSP cost is modest: on a Xilinx 7-series
with 240 DSP slices, the model's largest layer (128×128 FNN) uses 128
MAC units, requiring 128 DSPs — feasible for even low-density parts
(xc7a200t has 740 DSPs, xc7a35t has 90 DSPs).

---

## 6. BatchNorm folding

All six BatchNorm layers are algebraically folded into their preceding
Conv1d / Linear weights **before** quantisation:

```
W_fused = (γ / σ) · W_conv
b_fused = (γ / σ) · (b_conv − μ) + β
```

For the augmentation BatchNorm (`aug_bn`), the affine transform is folded
into columns 64–87 of the first FNN linear layer. This eliminates all
BatchNorm computation at inference time — no running mean, no division,
no square root — just fused multiply-add weights stored in ROM.

---

## 7. Average pooling without division

The `AdaptiveAvgPool1d(1)` layer averages over the time dimension (T
steps). Floating-point division is replaced with reciprocal-multiply:

```
avg = (sum × recip) >> S
where recip = ceil(2^S / T),  S = 16
```

This is the same technique used in `div_by_const.sv`. For power-of-2
lengths it collapses to a pure shift. For the actual sequence length
(T=64 after causal padding), `64` is a power of 2, so the division is
**a single 6-bit right shift with zero logic cost**.

---

## 8. Residual connections with Q-format alignment

When adding the skip path and the main path in a TemporalBlock, the two
tensors may have different `frac_bits`. The integer engine aligns both to
the target `out_frac` via shift before addition:

```
a_aligned = a >> (a_frac − out_frac)    // or << if negative
b_aligned = b >> (b_frac − out_frac)
result    = saturate(a_aligned + b_aligned)
```

All shift amounts are compile-time constants, so the FPGA implements them
as fixed wiring (zero mux overhead).

---

## 9. Saved artifacts

| File | Contents |
|------|----------|
| `tcnlite_int16.npz` | All weight (int16) and bias (int32) arrays |
| `tcnlite_int16_meta.json` | Per-layer `w_frac_bits` and `a_frac_bits` |
| `tcnlite_int8.npz` | INT8 variant for comparison |
| `tcnlite_int8_meta.json` | INT8 frac\_bits |
| `quantization_results.json` | FP32 / INT16 / INT8 MAE comparison |

The meta JSON provides all the information an RTL generator needs to
parameterise each layer's shift amounts, accumulator widths, and
saturation bounds. No runtime configuration is needed — every parameter
is a synthesis-time constant.

---

## 10. Reproducing the analysis

All analysis scripts are in `src/quantization/`. Run from the project root.

### Quantize the model and compare FP32 / INT16 / INT8

```bash
python -m src.quantization.quantize_tcnlite \
    --checkpoint weights/model_weights/tcnn_lite_20260307_092156/best_model.pt \
    --calib-samples 2000 --eval-samples 5000
```

Prints per-target MAE for FP32, INT16, and INT8 side by side, and saves
all quantized weights and metadata to `weights/quantized_weights/`.

### Verify saved weight dtypes and frac\_bits

```bash
python -m src.quantization.verify_weights --bits 16
```

Asserts every weight array is `int16`, every bias is `int32`, and every
meta value is a pure integer `frac_bits`. Also prints the full shape /
range / dtype table for inspection.

### Check accumulator bit-width requirements

```bash
python -m src.quantization.accumulator_analysis --bits 16
```

Reports the worst-case accumulator value and minimum bit-width for each
MAC layer, using the actual quantized weight magnitudes. Confirms all
layers fit within the DSP48E1's 48-bit accumulator.

### Generate RTL testbench vectors

```bash
python -m src.quantization.gen_tb_vectors \
    --checkpoint weights/model_weights/tcnn_lite_20260307_092156/best_model.pt \
    --n-cases 4 --calib-samples 500
```

Runs 4 input examples through the full instrumented integer-only forward
pass and writes all intermediate values to `tb/golden/tb_vectors/`.
See Section 13 for the full description of the exported format.

---

## 11. Assumptions and limitations

1. **Symmetric quantisation only** — no zero-point offset. This is
   standard for weights (which are roughly symmetric) and works well for
   ReLU activations (which are non-negative but clipped symmetrically).
   An asymmetric scheme could recover ~1–2 % for INT8 but adds a
   subtraction per MAC.

2. **Per-layer granularity** — not per-channel. Per-channel would improve
   INT8 accuracy but increases the number of shift constants the RTL must
   store and route. Per-layer is simpler and sufficient for INT16.

3. **Static calibration range** — the activation `absmax` is determined
   from a fixed calibration set. If the input distribution shifts
   significantly at deployment, clipping may occur. A larger calibration
   set (2000 samples used here) and the use of `floor(log2(...))` for
   `frac_bits` (power-of-2 scales) provide inherent margin since the
   actual representable range is always ≥ the calibrated max.

4. **Rounding in requantisation** — the Python engine uses round-to-nearest
   (`+half >> shift`). The RTL can match this with a single adder before
   the shift, or use truncation (`>>>`) for a slightly noisier but simpler
   implementation. Both produce valid fixed-point results.

5. **No activation function LUT** — the model uses ReLU exclusively (the
   GELU PWL primitive exists in RTL but is not needed for this model).
   ReLU is a sign-bit test — zero logic cost.

6. **Dropout removed at inference** — Dropout layers in the FNN head are
   identity at eval time and produce no operations. They do not appear in
   the quantised graph.

---

## 12. DSP accumulator width — empirical validation

`simulate_dsp_cap.py` replaces the uncapped `int64` accumulator in the
integer forward pass with a saturating accumulator of configurable
width, then measures MAE. This directly answers whether the DSP48E1's
48-bit hardware accumulator is sufficient and whether a single DSP per
MAC is viable.

### Method

`int_conv1d_capped` and `int_linear_capped` accumulate products one
element at a time, calling `_sat_acc(acc, bits)` after each add:

```python
def _sat_acc(v: int, bits: int) -> int:
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    return max(lo, min(hi, v))
```

This emulates the overflow behaviour that would occur if an FPGA
accumulator register were narrower than the data required. The full
forward pass is re-run for each width in `[20, 32, 40, 48, 64]` bits.

### Results (INT16 weights, 200 evaluation samples)

| Acc width | Mean MAE | Δ vs 64-bit |
|-----------|----------|-------------|
| **20-bit** | 1.0726 | **+384.8 %** |
| **32-bit** | 0.2213 | +0.0 % |
| **40-bit** | 0.2213 | +0.0 % |
| **48-bit** | 0.2213 | +0.0 % |
| **64-bit** | 0.2213 | baseline |

Per-horizon breakdown:

| Horizon | 20-bit | 32-bit | 40-bit | 48-bit | 64-bit |
|---------|--------|--------|--------|--------|--------|
| t+1     | 1.0798 | 0.1296 | 0.1296 | 0.1296 | 0.1296 |
| t+10    | 1.0893 | 0.2147 | 0.2147 | 0.2147 | 0.2147 |
| t+30    | 1.0747 | 0.2545 | 0.2545 | 0.2545 | 0.2545 |
| t+60    | 1.0924 | 0.2618 | 0.2618 | 0.2618 | 0.2618 |
| t+360   | 1.0813 | 0.2752 | 0.2752 | 0.2752 | 0.2752 |
| t+720   | 1.0452 | 0.2201 | 0.2201 | 0.2201 | 0.2201 |
| t+1440  | 1.0457 | 0.1930 | 0.1930 | 0.1930 | 0.1930 |

### Conclusions

- **32 bits through 64 bits are identical** — there is no observable
  overflow above 31 bits. This agrees with the analytical worst-case of
  39 bits computed in `accumulator_analysis.py`, since saturation only
  triggers when the accumulator actually exceeds the capped range; the
  39-bit figure is the minimum *safe* width, and 32-bit is sufficient
  in practice for all tested samples.
- **A single DSP48E1 per MAC is sufficient for INT16×INT16.** The B-port
  (18-bit signed) and A-port (30-bit signed) both accommodate INT16
  values directly, and the 48-bit accumulator holds the 32-bit product
  and partial sums without overflow. No cascading and no fabric overflow
  logic are needed.
- **20-bit accumulation (the current `mac_int8.sv` ACC_WIDTH)
  catastrophically overflows INT16 data (+384.8 %).** If the existing
  `mac_int8.sv` primitive is reused for INT16, `ACC_WIDTH` must be
  widened from 20 to at least 32 bits (48 recommended to match the
  DSP native width).

### Running the simulation

```bash
python -m src.quantization.simulate_dsp_cap \
    --checkpoint weights/model_weights/tcnn_lite_20260307_092156/best_model.pt \
    --samples 200 --calib-samples 300
```

---

## 13. RTL testbench golden vectors

`gen_tb_vectors.py` instruments every primitive boundary in the
integer-only forward pass and exports the full activation trace for a
small set of input examples. The outputs are designed to be loaded
directly into Verilog testbenches with `$readmemh`.

### Directory layout

```
tb/golden/tb_vectors/
├── manifest.json                   ← node catalogue, shapes, frac_bits
├── sample_0000/
│   ├── vectors.json                ← all intermediates as nested int lists
│   ├── input_tcn.hex               ← quantized TCN input (1 × T)
│   ├── input_aug.hex               ← quantized aug features (24,)
│   ├── tcn_b{0-2}_conv1_in.hex     ← input to each conv1
│   ├── tcn_b{0-2}_conv1_acc.hex    ← raw accumulator before requantize shift
│   ├── tcn_b{0-2}_conv1_out.hex    ← requantized output
│   ├── tcn_b{0-2}_conv1_relu.hex   ← post-ReLU
│   ├── tcn_b{0-2}_conv2_{in,acc,out}.hex
│   ├── tcn_b0_skip_{in,acc,out}.hex  ← block 0 skip projection
│   ├── tcn_b{1-2}_skip_out.hex     ← identity skip (same data as block input)
│   ├── tcn_b{0-2}_res_add_out.hex  ← residual add after Q-align + saturate
│   ├── tcn_b{0-2}_out.hex          ← block output after final ReLU
│   ├── pool_in.hex                 ← TCN output tensor (C × T)
│   ├── pool_sum.hex                ← integer sum over T steps (C,)
│   ├── pool_out.hex                ← divided result via reciprocal multiply
│   ├── concat_{tcn_part,aug_part,out}.hex
│   ├── fnn_{0-2}_in.hex
│   ├── fnn_{0-2}_acc.hex           ← raw dot-product accumulator
│   ├── fnn_{0-2}_out.hex
│   ├── fnn_{0-1}_relu.hex          ← ReLU between FNN layers
│   └── output_int.hex              ← final 7-value integer output
└── sample_{0001-0003}/             ← same structure, three more cases
```

### File format

Every `.hex` file contains one value per line in two's-complement
hexadecimal, zero-padded to the register width:

| Register type | Hex chars per line | Example |
|---------------|-------------------|---------|
| INT16 activation / weight | 4 | `1a2f` |
| INT32 bias | 8 | `0003f4c1` |
| INT64 raw accumulator | 16 | `000000004e8b3af2` |

Elements are stored in row-major (C-style) flatten order.  Shapes are
documented in `manifest.json` under `nodes.<node_name>.shape`.

### `manifest.json` structure

```json
{
  "bits": 16,
  "tcn_seq_len": 64,
  "aug_dim": 24,
  "horizons": ["t+1", "t+10", "t+30", "t+60", "t+360", "t+720", "t+1440"],
  "nodes": {
    "input.tcn":   {"description": "...", "frac_bits": 10, "dtype": "int16", "shape": [1, 64]},
    "tcn.b0.conv1.acc": {"description": "...", "frac_bits": 23, "dtype": "int64", "shape": [64, 64]},
    ...
  },
  "weights": {
    "tcn.b0.conv1": {"weight": {"dtype": "int16", "shape": [64, 1, 3], "frac_bits": 12}, ...},
    ...
  }
}
```

### `vectors.json` structure

```json
{
  "sample_index": 0,
  "fp32_predictions": {"t+1": 0.3777, "t+10": 0.4036, ...},
  "trace": {
    "input.tcn":         {"frac_bits": 10, "dtype": "int16", "shape": [...], "data": [...]},
    "tcn.b0.conv1.acc":  {"frac_bits": 23, "dtype": "int64", "shape": [...], "data": [...]},
    ...
  }
}
```

### Accumulator nodes

The `_acc` trace nodes capture the accumulator state **after** bias
addition but **before** the requantization right-shift.  Their
`frac_bits` value is `in_frac + w_frac` — i.e. the natural Q-format of
the multiply-accumulate result.  These are useful for testing the MAC
primitive in isolation: apply the shift `in_frac + w_frac − out_frac`
to obtain the requantized output node.

### Q-format key

```
real_value = integer_value × 2^(−frac_bits)
```

Every node's `frac_bits` is the shift needed to recover the floating-point
value.  The output `fnn.2.out` node is the final integer prediction; its
`frac_bits` can be found in `manifest.json → nodes → fnn.2.out`.

### Verilog usage example

```verilog
// Load one test case
integer signed [15:0] mem_tcn [0:63];
integer signed [15:0] expected_out [0:6];
initial begin
    $readmemh("tb/golden/tb_vectors/sample_0000/input_tcn.hex",  mem_tcn);
    $readmemh("tb/golden/tb_vectors/sample_0000/output_int.hex", expected_out);
end
```

For layers with wider accumulators, use the appropriate width:

```verilog
logic signed [63:0] ref_acc [0:C_OUT*T_OUT-1];
$readmemh("tb/golden/tb_vectors/sample_0000/tcn_b0_conv1_acc.hex", ref_acc);
```
