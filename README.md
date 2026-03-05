# EdgeAI FPGA Hackathon - RTL Reference

This document describes the **current RTL implementation** in this repository as of March 2026.
It is intended to be a hardware/verification reference, not a model-research report.

## 1. Scope and Current Status

Implemented pipeline in hardware-oriented RTL:
1. 1-minute power samples stream into a top-level wrapper (`hybrid_forecaster_top`).
2. `aug_feature_top` computes 42 engineered features (INT16 Q8.7).
3. `light_tcn_top` computes neural representation (`repr[64]`) and 6 horizon neural predictions (INT8).
4. Features for trees are formed in hardware: `tree_features[106] = aug[42] ++ sign_extend(repr[64])`.
5. `tree_ensemble_top` evaluates one horizon at a time using per-horizon tree memories.
6. Controller (testbench today, PS/AXI in deployment) repeats tree evaluation for all 6 horizons.

This is the active architecture in `rtl/` and `tb/`.

## 2. Design Intent

- Target use case: deployable fixed-point inference pipeline for edge forecasting.
- Primary correctness criterion: RTL matches the project’s hardware-style INT8/INT16 reference model.
- Secondary criterion: acceptable drift from FP32 baseline.
- The design intentionally uses integer approximations for LayerNorm/GELU and deterministic truncation/saturation.

## 3. System-Level Architecture

Top-level module:
- `rtl/top/hybrid_forecaster_top.sv`

Sub-blocks:
- Feature extractor: `rtl/features/aug_feature_top.sv`
- Neural branch: `rtl/neural/light_tcn_top.sv`
- Tree accelerator: `rtl/trees/tree_ensemble_top.sv`

High-level dataflow:
- Inputs per sample:
  - `sample_in` (INT16 Q8.7 raw power)
  - `x_nn_in` (INT8 standardized neural input)
  - timestamp fields (`hour`, `minute`, `day_of_week`, `month`)
  - `sample_valid`
- Parallel computation:
  - Augmented features (42 x INT16)
  - Neural branch (repr + neural_preds)
- Fusion for trees:
  - `tree_features[0..41] = aug_features`
  - `tree_features[42..105] = sign-extended repr`
- Horizon loop:
  - Load tree nodes + offsets for one horizon
  - Pulse `tree_start`
  - Wait `tree_done`, read `tree_prediction`

## 4. Interface Contract (Top-Level)

`hybrid_forecaster_top` key ports:

Inputs:
- Stream/control:
  - `clk`, `rst_n`
  - `sample_in[15:0]`, `x_nn_in[7:0]`, `sample_valid`
  - `clear_window`
- Time fields:
  - `hour[4:0]`, `minute[5:0]`, `day_of_week[2:0]`, `month[3:0]`
- Neural externals:
  - `aug_feats_nn[42]` (INT8 pre-quantized aug vector for neural fusion)
  - all neural weights for blocks/trunk/heads
- Tree externals:
  - write ports for node BRAM and offset RAM
  - `tree_start`, `tree_n_trees`, `tree_baseline`

Outputs:
- `aug_features[42]` (INT16)
- `repr_out[64]` (INT8)
- `neural_preds[6]` (INT8)
- `neural_done`
- `tree_features[106]` (INT16)
- `tree_prediction` (INT32)
- `tree_done`
- `window_count`

Window semantics:
- `window_count` increments on each `sample_valid` until `SEQ_LEN`.
- Assert `clear_window` to reset sequence-local state for a new 50-sample window.

## 5. Numeric Representation and Arithmetic Policy

## 5.1 Data formats
- Raw sample / augmented features / tree input: INT16 Q8.7
- Neural activations/weights/biases: INT8 signed
- Tree leaves and baseline: INT16 interpreted as Q2.13, accumulated in INT32

## 5.2 Arithmetic rules
- MAC accumulation in wider integers (typically INT32).
- Requantization via arithmetic right shift (`>>> FRAC_BITS`).
- Saturation to INT8 or INT16 at stage outputs.
- No stochastic rounding.
- LayerNorm and GELU are integer approximations, not FP ops.

## 5.3 Why this policy
- Deterministic bit-accurate behavior across simulation/synthesis.
- Good mapping to DSP + LUT resources.
- Simple formal/traceability path against Python fixed-point emulation.

## 6. Quantization and Scaling Decisions (Current RTL)

The current neural path uses a **per-stage shift schedule** (introduced after observing saturation under uniform Q0.7 shifts).

Backbone (`tcn_backbone`):
- Block0: `conv1=4`, `conv2=6`, `skip=4`
- Block1: `conv1=5`, `conv2=6`, `skip=5`
- Block2: `conv1=5`, `conv2=6`, `skip=5`

Trunk (`light_tcn_top -> trunk`):
- `l1=4`, `l2=6`

Heads (`light_tcn_top -> prediction_heads`):
- `l1=5`, `l2=7`

Files wiring these parameters:
- `rtl/neural/tcn_backbone.sv`
- `rtl/neural/light_tcn_top.sv`

Python hardware emulation mirror:
- `tb/golden/golden_gen.py`

Important caveat:
- `src/quantization/quantize_int8.py` evaluates dequantized-weight FP32 models; that metric can look optimistic vs true fixed-point pipeline behavior.

## 7. Neural Subsystem Details

## 7.1 `input_augment.sv`
Transforms scalar stream into 3 channels:
- `ch0 = x[t]`
- `ch1 = x[t] - x[t-1]`
- `ch2 = ch1[t] - ch1[t-1]`

Behavior:
- First sample outputs zeroed deltas.
- Saturates to INT8.

## 7.2 `causal_conv1d.sv`
- True causal conv with left history only.
- Shift-register depth: `(K-1)*DIL`.
- One timestep per cycle; one-cycle output register latency.
- Uses per-instance `FRAC_BITS` for output quantization.

## 7.3 `tcn_block.sv`
Per block:
1. Conv1
2. LN1 (integer mean/var + LUT-ish inverse sqrt)
3. GELU LUT
4. Conv2
5. LN2
6. GELU LUT
7. Residual add with delayed/projection skip

Notes:
- Skip path delayed by 2 cycles to match Conv1/Conv2 pipeline.
- Identity skip when channel counts match.
- Projection skip (`1x1`) when channel counts differ.

## 7.4 `tcn_backbone.sv`
- 3 chained `tcn_block`s.
- Dilations: 1, 2, 4.
- Approximate receptive field: 29 timesteps.
- Streaming latency documented in code as ~9 cycles (block pipelines).

## 7.5 `multiscale_pool.sv`
From 50 timesteps x 16 channels, produces 128-vector:
- global mean (16)
- last5 flat (80)
- mean10 (16)
- mean20 (16)

## 7.6 `trunk.sv`
- `Linear(172 -> 128)` -> `LN` -> `GELU`
- `Linear(128 -> 64)` -> `LN` -> `GELU`
- Output is `repr[64]`

## 7.7 `prediction_heads.sv`
6 parallel heads:
- `Linear(64 -> 16)` -> `LN` -> `GELU` -> `Linear(16 -> 1)`
- Produces `pred_out[6]` and shared `pred_valid`.

## 8. Feature Extraction Subsystem (42 Features)

Top module:
- `rtl/features/aug_feature_top.sv`

Feature order (fixed, contract-critical):
- `[0:4]` last values (5)
- `[5:8]` lag deltas `[1,5,15,30]` (4)
- `[9:17]` rolling means `[5,10,15,30,60,180,360,720,1440]` (9)
- `[18:21]` rolling stds `[15,60,360,1440]` (4)
- `[22:25]` power stats `[hour,day,week,month]` (4)
- `[26:31]` cyclic time `[sin/cos hour,dow,month]` (6)
- `[32:35]` autocorr `[(5,30),(15,60),(30,60),(60,120)]` (4)
- `[36:38]` ranges `[30,360,1440]` (3)
- `[39:41]` EMA alphas `[0.1,0.3,0.7]` (3)

Internal architecture:
- Shared `circ_buffer` (depth 1440, width 16).
- Sequencer FSM triggers sub-engines in phases to share lag-read port.
- Parallel engines where lag reads are unnecessary (e.g., cyclic time/EMA).

### 8.1 `circ_buffer.sv`
- Circular RAM with lag-based read API.
- `lag=0` gives most recent sample.
- Designed to map cleanly to BRAM.

### 8.2 `rolling_stats.sv`
- Maintains running sums/sum_squares for selected windows.
- Produces 9 means + 4 stds in fixed-point.
- Uses integer sqrt helper.

## 9. Tree Subsystem Details

Top module:
- `rtl/trees/tree_ensemble_top.sv`

Contains:
- `tree_node_fetch` (node memory)
- `tree_traversal` (single-tree walker)
- `ensemble_accumulator` (loops over trees and accumulates)
- writable offset memory for per-horizon reload

## 9.1 Node encoding (`tree_traversal.sv`)
64-bit node format:
- `[63]` is_leaf
- `[62:56]` feature_idx
- `[55:40]` threshold (INT16 Q8.7)
- `[39:33]` left_child_idx
- `[32:26]` right_child_idx
- `[25:10]` leaf_value (INT16 Q2.13)
- `[9:0]` padding

## 9.2 Traversal FSM
States:
- `S_IDLE` -> wait start
- `S_FETCH` -> issue node address
- `S_EXEC` -> decode compare / descend / leaf detect
- `S_DONE` -> pulse done

Complexity:
- Approx ~2 cycles per level + overhead (see module comments).

## 9.3 Ensemble accumulation
- Baseline loaded at `start`.
- For each tree index:
  - read base offset
  - launch traversal
  - accumulate signed leaf in INT32
- `prediction = baseline + sum(leaves)`
- `done` pulses for completed horizon.

## 10. Control Sequencing for 6 Horizons

Expected external sequencing per window:
1. Feed 50 samples (with `sample_valid`).
2. Wait for `neural_done`.
3. For horizon `h=0..5`:
   - Write nodes/offsets for horizon `h`.
   - Set `tree_n_trees`, `tree_baseline` from horizon metadata.
   - Pulse `tree_start`.
   - Wait `tree_done`, read `tree_prediction`.
4. Assert `clear_window` before next 50-sample batch.

Rationale:
- Reuses one tree engine instance across horizons.
- Saves area versus six parallel tree engines.

## 11. Verification Strategy and Current Testbenches

Core top-level benches:
- `tb/top/tb_hybrid_forecaster_top.sv`
  - integration and sequencing behavior
- `tb/top/tb_phase6_verify.sv`
  - real INT8 weights + golden comparison
  - includes neural repr/pred checks and tree horizon sweeps
- `tb/top/tb_fp_vs_rtl.sv`
  - generates RTL dumps for FP/INT8/RTL comparison script

Golden/model scripts:
- `tb/golden/golden_gen.py`
  - exports weight hex + expected tensors + activation traces
- `tb/golden/fp_vs_rtl_compare.py`
  - 3-way compare: FP32 vs INT8 emu vs RTL

Pass criterion emphasis:
- Primary: INT8 emulation and RTL agree within tiny integer tolerance.
- Secondary: quantify fixed-point drift from FP32.

## 12. Build and Run (Verilator)

Environment assumptions:
- Linux
- Verilator 5.x
- C++ toolchain (g++)
- run from repository root

### 12.1 Build/run `tb_phase6_verify`
```bash
verilator --binary --timing -j 0 --top-module tb_phase6_verify -Wno-fatal \
  tb/top/tb_phase6_verify.sv \
  rtl/top/hybrid_forecaster_top.sv \
  rtl/neural/light_tcn_top.sv rtl/neural/tcn_backbone.sv rtl/neural/tcn_block.sv \
  rtl/neural/causal_conv1d.sv rtl/neural/input_augment.sv rtl/neural/multiscale_pool.sv \
  rtl/neural/linear_layer.sv rtl/neural/trunk.sv rtl/neural/prediction_heads.sv \
  rtl/primitives/layernorm_int8.sv rtl/primitives/gelu_pwl.sv \
  rtl/primitives/mac_int8.sv rtl/primitives/mac_array.sv rtl/primitives/div_by_const.sv \
  rtl/features/aug_feature_top.sv rtl/features/circ_buffer.sv rtl/features/rolling_stats.sv \
  rtl/features/cyclic_time.sv rtl/features/ema_engine.sv rtl/features/power_stats.sv \
  rtl/features/autocorr_engine.sv rtl/features/rolling_range.sv rtl/features/last_vals_and_deltas.sv \
  rtl/trees/tree_ensemble_top.sv rtl/trees/tree_traversal.sv rtl/trees/tree_node_fetch.sv \
  rtl/trees/ensemble_accumulator.sv

./obj_dir/Vtb_phase6_verify
```

### 12.2 Build/run `tb_fp_vs_rtl`
```bash
verilator --binary --timing -j 0 --top-module tb_fp_vs_rtl -Wno-fatal \
  tb/top/tb_fp_vs_rtl.sv \
  rtl/top/hybrid_forecaster_top.sv \
  rtl/neural/light_tcn_top.sv rtl/neural/tcn_backbone.sv rtl/neural/tcn_block.sv \
  rtl/neural/causal_conv1d.sv rtl/neural/input_augment.sv rtl/neural/multiscale_pool.sv \
  rtl/neural/linear_layer.sv rtl/neural/trunk.sv rtl/neural/prediction_heads.sv \
  rtl/primitives/layernorm_int8.sv rtl/primitives/gelu_pwl.sv \
  rtl/primitives/mac_int8.sv rtl/primitives/mac_array.sv rtl/primitives/div_by_const.sv \
  rtl/features/aug_feature_top.sv rtl/features/circ_buffer.sv rtl/features/rolling_stats.sv \
  rtl/features/cyclic_time.sv rtl/features/ema_engine.sv rtl/features/power_stats.sv \
  rtl/features/autocorr_engine.sv rtl/features/rolling_range.sv rtl/features/last_vals_and_deltas.sv \
  rtl/trees/tree_ensemble_top.sv rtl/trees/tree_traversal.sv rtl/trees/tree_node_fetch.sv \
  rtl/trees/ensemble_accumulator.sv

./obj_dir/Vtb_fp_vs_rtl
```

### 12.3 3-way compare flow
```bash
python3 tb/golden/fp_vs_rtl_compare.py --generate
./obj_dir/Vtb_fp_vs_rtl
python3 tb/golden/fp_vs_rtl_compare.py --compare
```

## 13. File/Artifact Conventions

Neural weight export:
- `tb/golden/nn_weights/*.hex`
- `tb/golden/nn_weights/manifest.json`

Expected output artifacts:
- `tb/golden/expected/*.hex`
- `tb/golden/expected/activations/*.hex`

Tree memory artifacts:
- `rtl/trees/mem/trees_h*.hex`
- `rtl/trees/mem/offsets_h*.hex`
- `rtl/trees/mem/meta_h*.txt`

## 14. FPGA Deployment Assumptions

Assumed platform model:
- Zynq-7020-class SoC (PS orchestrates, PL computes).

Current partitioning assumption:
- PL:
  - feature extraction
  - neural branch
  - tree traversal/accumulation
- PS or supervisory control:
  - stream ingest and normalization for `x_nn_in`
  - supply `aug_feats_nn`
  - per-horizon tree memory loading and start sequencing
  - optional AXI-Lite/A DMA integration (not yet codified as RTL bus wrappers)

Throughput/latency behavior:
- sample ingest: 1 sample per valid cycle
- neural inference completion: signaled by `neural_done` after a 50-sample window and internal pipeline latency
- tree inference completion: per-horizon `tree_done`

## 15. Known Limitations and Practical Notes

- FP32 equality is not expected; this design is fixed-point approximate.
- Integer LayerNorm/GELU approximations are deliberate for synthesizability.
- Quantization quality measured by dequantized FP32 models can under-represent true hardware drift.
- If arithmetic policies are changed (shifts/LN/GELU), regenerate golden files and rerun top-level verification.

## 16. Quick Checklist for RTL Changes

When modifying arithmetic or module contracts:
1. Update Python mirror (`tb/golden/golden_gen.py`) if behavior changed.
2. Regenerate goldens.
3. Run `tb_phase6_verify`.
4. Run `tb_fp_vs_rtl` + `fp_vs_rtl_compare.py --compare`.
5. Confirm integer-domain RTL-vs-INT8 match remains tight.

---

For model-training details, see `src/` scripts and model-specific docs. This README is intentionally focused on the implemented RTL datapath, control contracts, and verification execution.
