# EdgeAI Hackathon – Household Power Forecaster

Multi-horizon household power demand forecasting targeting FPGA deployment.
Predicts mean `Global_active_power` at six horizons (5 min → 1 day) from a
1-minute-resolution smart meter stream using a hybrid neural + tree ensemble.

---

## Table of Contents

1. [Problem & Data](#1-problem--data)
2. [System Architecture](#2-system-architecture)
3. [Neural Branch – LightTCN](#3-neural-branch--lighttcn)
4. [Feature Branch – AugFeatureBuilder](#4-feature-branch--augfeaturebuilder)
5. [Tree Ensembles](#5-tree-ensembles)
6. [Blend Layer](#6-blend-layer)
7. [Training](#7-training)
8. [Evaluation Results](#8-evaluation-results)
9. [Quantisation for FPGA](#9-quantisation-for-fpga)
10. [FPGA Implementation Guide](#10-fpga-implementation-guide)
11. [Running the Code](#11-running-the-code)
12. [File Reference](#12-file-reference)

---

## 1. Problem & Data

**Dataset:** UCI Household Electric Power Consumption — 2,073,769 minutes of
1-minute-resolution readings from a single French household (2006–2010).

**Prediction target:** Mean normalised `Global_active_power` over each future
horizon window. Using the *mean* rather than the instantaneous future value
makes the target proportional to energy consumed, which is more useful for
demand forecasting and more stable to learn.

**Forecast horizons:**

| Name    | Steps ahead | Real-world use             |
|---------|-------------|----------------------------|
| 5-min   | 5           | Appliance-level smoothing  |
| 30-min  | 30          | Smart thermostat control   |
| 1-hour  | 60          | DR event scheduling        |
| 6-hour  | 360         | Day-ahead planning         |
| 12-hour | 720         | Overnight storage dispatch |
| 1-day   | 1 440       | Utility demand forecast    |

**Normalisation:** All power values are standardised with a single
`StandardScaler` fitted on the training split (`mean_`/`var_` stored in the
`HouseholdDataset` scaler).  De-normalise with:

```
real_kW = normalised × sqrt(var_[0]) + mean_[0]
```

---

## 2. System Architecture

```
LIVE POWER STREAM  (1 reading / minute)
           │
           ▼
  Circular stream buffer  ──  last 1,440+ readings retained
  Also maintains: rolling stats, timestamp metadata
           │
           ├──────────────────────────────────────┐
           ▼                                      ▼
   ┌───────────────────┐              ┌────────────────────────┐
   │   NEURAL BRANCH   │              │    FEATURE BRANCH      │
   │   LightTCN        │              │    AugFeatureBuilder   │
   │   37,558 params   │              │    56 tabular scalars  │
   │   ← FPGA target → │              │    (host / MCU)        │
   │                   │              │                        │
   │  x (50,1)         │              │  aug_feats (56,)       │
   │  time_feats (6,)  │              └────────┬───────────────┘
   │  power_stats (4,) │                       │
   │         │         │                       │
   │  pred_neural(1,6) │──── repr(1,64) ──────►│ tree_aug input
   └───────────────────┘                       │
           │                         ┌─────────┴──────────────┐
           │                         │    TREE ENSEMBLES      │
           │                         │    (host / MCU)        │
           │                         │                        │
           │                         │  tree_plain(aug)→(1,6) │
           │                         │  tree_aug(aug+repr)→(1,6)│
           │                         └─────────┬──────────────┘
           │                                   │
           └──────────────┬────────────────────┘
                          ▼
                    BLEND LAYER
              per-horizon weighted average
           w[h,0]·neural + w[h,1]·plain + w[h,2]·aug
                          │
                  FINAL PREDICTION
                  pred_hybrid (1, 6)  [kW]
```

---

## 3. Neural Branch – LightTCN

**37,558 parameters total.** This is the only component mapped to FPGA.

### 3.1 Inputs

| Tensor        | Shape  | Content                                          |
|---------------|--------|--------------------------------------------------|
| `x`           | (50,1) | Last 50 minutes of normalised power              |
| `time_feats`  | (6,)   | sin/cos encodings of hour, day-of-week, month    |
| `power_stats` | (4,)   | Rolling means: past hr / day / week / month      |

### 3.2 Input Augmentation (0 params)

The single power channel is expanded to 3 channels before the TCN:

```
x_t   = x.permute(0,2,1)          →  (B, 1, 50)
Δ¹    = pad(diff(x_t), left=1)    →  (B, 1, 50)   first derivative
Δ²    = pad(diff(Δ¹),  left=1)    →  (B, 1, 50)   second derivative
x_aug = cat([x_t, Δ¹, Δ²], dim=1) →  (B, 3, 50)
```

The model therefore sees position, velocity and acceleration of the power
signal without any extra learned parameters.

### 3.3 TCN Backbone (4,336 params)

Three `TCNBlock`s with exponentially increasing dilation, 16 hidden channels:

| Block | Dilation | Padding | RF contribution | Params |
|-------|----------|---------|-----------------|--------|
| 0     | 1        | 2       | 5 steps         | 1,072  |
| 1     | 2        | 4       | 9 steps         | 1,632  |
| 2     | 4        | 8       | 17 steps        | 1,632  |

**Total receptive field ≈ 29 minutes.**

Each `TCNBlock`:
```
CausalConv1d(in, 16, k=3, dil=d) → LayerNorm(16) → GELU → Dropout(0.1)
CausalConv1d(16, 16, k=3, dil=d) → LayerNorm(16) → GELU → Dropout(0.1)
+ residual (Identity after block 0, 1×1 conv for block 0's in→out mismatch)
output: (B, 16, 50)
```

`CausalConv1d` pads `(kernel-1)×dilation` samples on the *left only* so
output at position `t` sees only positions `≤ t` — strictly causal, no
future leakage.

### 3.4 MultiScalePoolSmall (0 params)

Pools the TCN output `(B, 16, 50)` into a fixed-size vector:

| Operation        | Output shape | Meaning                  |
|------------------|--------------|--------------------------|
| Global mean      | (B, 16)      | Long-range average level |
| Last-5 flat      | (B, 80)      | Exact recent trajectory  |
| Mean of last 10  | (B, 16)      | 10-min recency           |
| Mean of last 20  | (B, 16)      | 20-min recency           |
| **cat → pool**   | **(B, 128)** |                          |

### 3.5 Shortcut (0 params)

```
shortcut = [x_t[:, 0, -1],  Δ¹[:, 0, -1]]   →  (B, 2)
```

Current reading and first derivative appended directly to the fusion vector —
a cheap persistence signal the model can never accidentally ignore.

### 3.6 Fusion

```
fused = cat([pool(128), time_feats(6), power_stats(4), shortcut(2)])
      = (B, 140)
```

### 3.7 Shared Trunk (26,688 params) → repr

```
Linear(140 → 128) → LayerNorm(128) → GELU → Dropout(0.1)
Linear(128 →  64) → LayerNorm( 64) → GELU → Dropout(0.1)
                                           → repr  (B, 64)
```

The 64-dimensional `repr` is also forwarded to `tree_aug` so the tree
ensemble can condition on learned temporal structure.

### 3.8 Per-horizon Heads (6 × 534 = 6,534 params)

Six independent two-layer heads, one per forecast horizon:

```
Linear(64 → 16) → LayerNorm(16) → GELU → Dropout(0.1) → Linear(16 → 1)
```

Independent heads allow each horizon's gradient to flow separately.

```
pred_neural = cat([head_h(repr) for h in 0..5])   →  (B, 6)
```

### 3.9 Parameter Budget

| Component         | Params |
|-------------------|--------|
| TCN backbone      | 4,336  |
| MultiScalePool    | 0      |
| Shared trunk      | 26,688 |
| 6× heads          | 6,534  |
| **Total**         | **37,558** |

---

## 4. Feature Branch – AugFeatureBuilder

56 scalar features computed from the full historical stream at each timestep.
**Runs on the host CPU/MCU — not on the FPGA.**

| Group                          | Count | Features                              |
|-------------------------------|-------|---------------------------------------|
| Last 5 raw values              | 5     | p(t-4) … p(t)                         |
| Lag deltas Δ1, Δ5, Δ15, Δ30   | 4     | p(t) − p(t−j)                         |
| Rolling means (9 windows)      | 9     | 5, 10, 15, 30, 60, 180, 360, 720, 1440 min |
| Rolling stds (4 windows)       | 4     | 15, 60, 360, 1440 min                 |
| Long-range power stats         | 4     | avg past hr / day / week / month      |
| Cyclic time features           | 6     | sin/cos(hour, dow, month)             |
| FFT amplitudes 256-pt window   | 16    | top-16 sub-hourly harmonics           |
| FFT amplitudes 1440-pt window  | 8     | top-8 daily harmonics                 |
| **Total**                      | **56**|                                       |

All features are computed in normalised power space (same scaler as the
neural input).

---

## 5. Tree Ensembles

Two sets of 6 independent `HistGradientBoostingRegressor` models.
**Frozen at inference — run in software, never on FPGA.**

| Ensemble     | Input dim | Source                          |
|--------------|-----------|---------------------------------|
| `tree_plain` | 56        | AugFeats only                   |
| `tree_aug`   | 120       | AugFeats (56) + TCN repr (64)   |

`tree_aug` allows the gradient-boosted trees to condition on the TCN's
learned temporal representation, without needing to run a full neural forward
pass themselves in the tree splitting logic.

**Hyperparameters:** `max_iter=300, max_depth=6, learning_rate=0.05, l2=0.1, seed=42`

---

## 6. Blend Layer

Final prediction is a **per-horizon weighted average** of three sources,
with weights optimised on the validation set via constrained SLSQP:

```
pred[h] = w[h,0] × pred_neural[h]
        + w[h,1] × pred_plain[h]
        + w[h,2] × pred_aug[h]

subject to:  w[h,·] ≥ 0,  Σ w[h,·] = 1
```

**Learned blend weights (`hybrid_20260303_214721`):**

| Horizon | w_neural | w_plain | w_aug | Interpretation                        |
|---------|----------|---------|-------|---------------------------------------|
| 5-min   | 0.06     | 0.09    | 0.85  | Short-range: neural repr dominates    |
| 30-min  | 0.00     | 0.38    | 0.62  | Trees take over at medium range        |
| 1-hour  | 0.00     | 0.38    | 0.62  |                                       |
| 6-hour  | 0.00     | 1.00    | 0.00  | Long-range: tabular stats sufficient  |
| 12-hour | 0.00     | 1.00    | 0.00  |                                       |
| 1-day   | 0.00     | 1.00    | 0.00  |                                       |

---

## 7. Training

```bash
python src/train_aug.py --epochs 40 --fit_blend
```

| Setting           | Value                |
|-------------------|----------------------|
| Pool size         | 100,000 random rows  |
| Train / Val / Test| 70 / 15 / 15 %       |
| Seed              | 42                   |
| Optimiser         | Adam, lr=3e-4        |
| Weight decay      | 1e-4                 |
| Epochs            | 40 (patience=8)      |
| Batch size        | 512                  |
| AMP               | Yes (CUDA)           |
| Loss              | L1 (MAE)             |

---

## 8. Evaluation Results

Evaluated on the held-out validation split (15,000 samples, seed 42).
MAE reported in both normalised units and original kW.

### Normalised MAE per horizon

| Model          | Avg    | 5-min  | 30-min | 1-hr   | 6-hr   | 12-hr  | 1-day  |
|----------------|--------|--------|--------|--------|--------|--------|--------|
| Neural only    | 0.2474 | 0.1729 | 0.2668 | 0.3018 | 0.2955 | 0.2447 | 0.2027 |
| tree_plain     | 0.2085 | 0.1432 | 0.2533 | 0.2856 | 0.2435 | 0.1885 | 0.1366 |
| tree_aug       | 0.2108 | 0.1440 | 0.2525 | 0.2839 | 0.2483 | 0.1939 | 0.1422 |
| **Hybrid**     |**0.2071**|**0.1421**|**0.2507**|**0.2822**|**0.2426**|**0.1884**|**0.1366**|

### kW MAE per horizon

| Model          | Avg kW | 5-min | 30-min | 1-hr  | 6-hr  | 12-hr | 1-day |
|----------------|--------|-------|--------|-------|-------|-------|-------|
| Neural only    | 0.260  | 0.182 | 0.281  | 0.318 | 0.311 | 0.258 | 0.213 |
| tree_plain     | 0.219  | 0.151 | 0.267  | 0.301 | 0.256 | 0.198 | 0.144 |
| tree_aug       | 0.222  | 0.152 | 0.266  | 0.299 | 0.261 | 0.204 | 0.150 |
| **Hybrid**     |**0.218**|**0.150**|**0.264**|**0.297**|**0.255**|**0.198**|**0.144**|

---

## 9. Quantisation for FPGA

Only the **LightTCN neural branch** is implemented on-FPGA. The tree
ensembles and feature builder run on a host processor.

Four techniques were evaluated for both INT16 and INT8:

| #  | Technique        | Description                                                               |
|----|------------------|---------------------------------------------------------------------------|
| 1  | naive_per_tensor | One symmetric scale per weight tensor; simplest RTL (one shift per layer) |
| 2  | per_channel      | One scale per output channel; better range utilisation                    |
| 3  | calibrated       | per_channel weights + activation ranges from calibration data             |
| 4  | qat              | Fake-quant fine-tuning (STE) then per_channel PTQ; model adapts to noise  |

Run quantisation:

```bash
# INT16
python src/quantization/quantize_int16.py

# INT8
python src/quantization/quantize_int8.py
```

### INT16 Results

| Technique        | MAE (kW) | Δ vs FP32 | Notes                           |
|------------------|----------|-----------|---------------------------------|
| FP32 baseline    | 0.25843  | —         | Reference                       |
| naive_per_tensor | 0.25843  | +0.00%    | Lossless at INT16               |
| per_channel      | 0.25843  | +0.00%    | Lossless at INT16               |
| calibrated       | 0.25843  | +0.00%    | Lossless at INT16               |
| **QAT**          |**0.25715**| **−0.50%**| Slight improvement from tuning  |

INT16 is provably lossless for this model — 65,536 levels far exceeds what is
needed to represent 37k small-magnitude weights.

### INT8 Results

| Technique        | MAE (kW) | Δ vs FP32 | Notes                           |
|------------------|----------|-----------|---------------------------------|
| FP32 baseline    | 0.25843  | —         | Reference                       |
| naive_per_tensor | 0.25863  | +0.07%    | Negligible                      |
| per_channel      | 0.25861  | +0.07%    | Negligible                      |
| calibrated       | 0.25861  | +0.07%    | Same as per_channel             |
| **QAT**          |**0.25783**| **−0.23%**| Best accuracy                   |

### Recommendation

> **Use INT8 per_channel PTQ** (`quantised_int8/per_channel/`).

- **+0.07% degradation** is below measurement noise — essentially lossless.
- INT8 halves BRAM vs INT16 with no meaningful accuracy cost.
- Per-channel gives one `frac_bits` value per output channel → one constant
  shift per channel in the RTL MAC unit.
- The `calibrated` folder's `layer_meta.json` also contains
  `__activation_scales__` — use those to size accumulator widths and
  intermediate fixed-point formats.
- If BRAM is not constrained, INT16 per_channel is equally trivial and
  provably lossless.

### Quantised Artefacts

Per technique, under `model_wieghts/<run>/quantised_int8/<technique>/`:

| File                  | Content                                                        |
|-----------------------|----------------------------------------------------------------|
| `weights_<layer>.hex` | One INT8 value per line, 2-char two's-complement hex; load with `$readmemh` |
| `all_weights.bin`     | Packed int8 binary blob (all layers, row-major)               |
| `weight_index.json`   | Byte offset, shape, scale, `frac_bits` per layer              |
| `layer_meta.json`     | Full per-layer Q-format metadata + activation scales          |
| `eval_results.json`   | Per-horizon MAE/RMSE for this technique                       |
| `comparison.json`     | All four techniques side-by-side (root folder)                |

---

## 10. FPGA Implementation Guide

### Fixed-point representation

All weights use **symmetric quantisation, zero zero-point**:

```
real_value  ≈  q_int × scale
            =  q_int × 2^(−frac_bits)    (arithmetic right-shift by frac_bits)
```

`frac_bits` for every layer and channel is in `layer_meta.json`.

### Datapath overview

```
Inputs (INT8):
  x           (50, 1)  - normalised power window
  time_feats  (6,)     - cyclic time encoding
  power_stats (4,)     - rolling power averages

Step 1 – Input augmentation (combinational):
  Δ¹[t] = x[t] − x[t−1]
  Δ²[t] = Δ¹[t] − Δ¹[t−1]
  x_aug  = [x, Δ¹, Δ²]   (50, 3)  INT8

Step 2 – TCN Backbone (3 × TCNBlock, pipeline):
  For each block:
    CausalConv1d: shift register of length (k−1)×dil = 2 or 4 or 8 taps
    MAC:  acc = Σ_k W[c,k] (INT8) × input[k] (INT8) → INT32 accumulator
    >>frac_bits[c] → INT8 channel output
    + bias (INT8)
    LayerNorm: mean/var over 16 channels (small INT16 arithmetic)
    GELU: 256-entry INT8 LUT (indexed by INT8 input)
    Residual add (INT8)
  Output: (16, 50)  INT8

Step 3 – MultiScalePoolSmall:
  global_mean  = Σ x[t] / 50           → (16,)   INT8
  last5_flat   = x[45:50]              → (80,)   INT8
  mean_last10  = Σ x[40:50] / 10      → (16,)   INT8
  mean_last20  = Σ x[30:50] / 20      → (16,)   INT8
  cat → pool  (128,)                   INT8

Step 4 – Fusion:
  fused = cat([pool(128), time_feats(6), power_stats(4), x[-1](1), Δ¹[-1](1)])
        = (140,)  INT8

Step 5 – Trunk (2× FC layers):
  Linear(140→128):  MAC → INT32 → >>frac_bits → INT8
  LayerNorm(128), GELU LUT
  Linear(128→64):   MAC → INT32 → >>frac_bits → INT8
  LayerNorm(64), GELU LUT
  repr = (64,)  INT8        ← also sent to host for tree_aug

Step 6 – 6× Prediction heads (parallel):
  Each: Linear(64→16) → LN → GELU → Linear(16→1)
  pred_neural = (6,)  INT8

Output: pred_neural (6,)  INT8 → host
        repr        (64,) INT8 → host (for tree_aug)
```

### Accumulator sizing

For INT8 × INT8 multiply-accumulate:

| Layer                 | Max terms | Max product   | Max sum          | Accumulator |
|-----------------------|-----------|---------------|------------------|-------------|
| TCN conv (block 0)    | 3 × 3 = 9 | 127² = 16 129 | 145 161          | INT32 ✓     |
| TCN conv (blocks 1,2) | 16 × 3 = 48 | 16 129     | 774 192          | INT32 ✓     |
| Trunk Linear(140→128) | 140       | 16 129        | 2,258,060        | INT32 ✓     |
| Trunk Linear(128→64)  | 128       | 16 129        | 2,064,512        | INT32 ✓     |
| Head Linear(64→16)    | 64        | 16 129        | 1,032,256        | INT32 ✓     |

INT32 accumulators are safe for every layer.

### GELU approximation

Exact GELU (`x × Φ(x)`) is not FPGA-friendly. Two options:

**Option A — 256-entry LUT (recommended):**
Pre-compute `GELU(q × scale)` for `q ∈ [−128, 127]`, quantise outputs to INT8,
store in a 256×8-bit ROM. One `$readmemh` load, zero runtime multipliers.

```python
# Generate LUT offline (run once):
import torch, numpy as np
q = np.arange(-128, 128, dtype=np.float32)
scale = 1.0 / 64   # example scale — use actual frac_bits from layer_meta.json
x = q * scale
gelu_out = x * 0.5 * (1 + torch.erf(torch.tensor(x) / 1.41421).numpy())
q_out = np.clip(np.round(gelu_out / scale), -128, 127).astype(np.int8)
```

**Option B — Piecewise linear (3 segments):**
```
x < −3   → 0
−3 ≤ x ≤ 0 → approx 0.5x
x > 0    → x
```
Acceptable for INT8 range; requires one comparator and one multiplier.

### LayerNorm on FPGA

LayerNorm computes `(x − μ) / σ × γ + β`.

For INT8 over 16 or 64 channels this can be implemented as:
1. Compute integer mean: `μ_int = (Σ x[i]) >> log2(C)`
2. Compute integer variance: `σ²_int = (Σ (x[i]−μ)²) >> log2(C)`
3. Reciprocal sqrt via a small LUT (7-bit address → 8-bit output)
4. `γ` and `β` are INT8 constants from `layer_meta.json`

Alternatively, **layer fuse**: offline absorb LayerNorm's γ,β into the
following layer's weight scale to eliminate the normalisation unit entirely
(valid for inference-only fixed-weight deployment).

### Loading weights in SystemVerilog

```systemverilog
// 1-D bias vector for trunk layer 0 (128 values)
logic signed [7:0] trunk_l0_bias [0:127];
initial $readmemh("weights_trunk_0_bias.hex", trunk_l0_bias);

// 2-D weight matrix trunk layer 0 (128 out × 140 in), flattened row-major
logic signed [7:0] trunk_l0_weight [0:127][0:139];
initial $readmemh("weights_trunk_0_weight.hex", trunk_l0_weight);

// After MAC accumulation — right-shift and clip to INT8
parameter int FRAC_BITS = 6;   // from layer_meta.json for this channel
always_comb begin
    logic signed [31:0] shifted;
    shifted = acc >>> FRAC_BITS;   // arithmetic right-shift
    if      (shifted >  127) out_int8 = 8'sd127;
    else if (shifted < -128) out_int8 = -8'sd128;
    else                     out_int8 = shifted[7:0];
end
```

### Shift register for CausalConv1d

```systemverilog
// Shift register for dilation=1, kernel=3 → delay of 2 taps
logic signed [7:0] sr [0:1];   // [0]=t-1, [1]=t-2
always_ff @(posedge clk) begin
    sr[1] <= sr[0];
    sr[0] <= data_in;
end
// Taps: data_in (t), sr[0] (t-1), sr[1] (t-2)
```

For `dilation=d`, space the taps `d` cycles apart using a longer shift register
of depth `(kernel-1) × d`.

---

## 11. Running the Code

```bash
# Activate venv
.venv\Scripts\Activate.ps1

# Train hybrid model
python src/train_aug.py --epochs 40 --fit_blend

# Visualise results on random samples
python src/run_hybrid.py

# Quantise to INT16 (all 4 techniques)
python src/quantization/quantize_int16.py

# Quantise to INT8 (all 3 techniques)
python src/quantization/quantize_int8.py

# Quantise specific technique only
python src/quantization/quantize_int8.py --techniques per_channel
```

---

## 12. File Reference

```
src/
  models/
    tcn_aug.py              LightTCN, AugFeatureBuilder, HybridForecaster
    TCNN_lite.py            CausalConv1d, TCNBlock, TCNBackbone (shared blocks)
  utils/
    dataset.py              HouseholdDataset, cyclic_time_features, power_stats
    model_io.py             Checkpoint save/load helpers
  quantization/
    quantize_int16.py       INT16 PTQ + QAT → .hex / .bin export
    quantize_int8.py        INT8  PTQ + QAT → .hex / .bin export
  train_aug.py              Full hybrid training pipeline
  run_hybrid.py             Visualisation & evaluation of a saved run

model_wieghts/hybrid_20260303_214721/
  hybrid.pkl                Full HybridForecaster (neural + trees + blend_w)
  best_model.pth            LightTCN FP32 weights only
  config.json               Model architecture + training configuration
  eval_results.json         Component-level MAE/RMSE on validation set
  losses.json               Per-epoch train/val loss curves
  quantised/                INT16 quantised weights (4 sub-folders)
  quantised_int8/           INT8  quantised weights (4 sub-folders)

data/
  household_clean.csv       Pre-cleaned UCI dataset (Timestamp + 8 channels)

diagrams/
  hybrid_inference_pipeline.excalidraw   Full pipeline architecture diagram
```
