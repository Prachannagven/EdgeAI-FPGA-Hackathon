# FPGA Implementation — LightTCN on Zynq-7020 (XC7Z020)

> Target: Full PL implementation, INT8 datapath, 64+ MACs (~150 DSPs), PWL GELU
> Model: `hybrid_v3_noblend` — calibrated per-channel INT8

## Phase 1 — Compute Primitives

- [ ] `rtl/primitives/mac_int8.sv` — 8×8→20-bit signed MAC, DSP48E1 mapped
- [ ] `tb/primitives/tb_mac_int8.sv`
- [ ] `rtl/primitives/mac_array.sv` — 64-wide parallel MAC array
- [ ] `tb/primitives/tb_mac_array.sv`
- [ ] `rtl/primitives/gelu_pwl.sv` — 5-segment piecewise-linear GELU (INT8 I/O)
- [ ] `tb/primitives/tb_gelu_pwl.sv`
- [ ] `rtl/primitives/layernorm_int8.sv` — fixed-point LayerNorm (VEC_LEN param)
- [ ] `tb/primitives/tb_layernorm_int8.sv`
- [ ] `rtl/primitives/div_by_const.sv` — reciprocal-multiply dividers for known constants
- [ ] `tb/primitives/tb_div_by_const.sv`

## Phase 2 — Neural Branch

- [ ] `rtl/neural/input_augment.sv` — Δ, Δ² augmentation (3-channel from 1-channel)
- [ ] `rtl/neural/causal_conv1d.sv` — parameterised causal conv with line buffers
- [ ] `tb/neural/tb_causal_conv1d.sv`
- [ ] `rtl/neural/tcn_block.sv` — residual block (2× conv+norm+gelu + skip)
- [ ] `tb/neural/tb_tcn_block.sv`
- [ ] `rtl/neural/tcn_backbone.sv` — 3-block TCN chain (dil 1,2,4)
- [ ] `tb/neural/tb_tcn_backbone.sv`
- [ ] `rtl/neural/multiscale_pool.sv` — 4-scale pooling → 128-elem vector
- [ ] `tb/neural/tb_multiscale_pool.sv`
- [ ] `rtl/neural/linear_layer.sv` — parameterised fully-connected layer
- [ ] `tb/neural/tb_linear_layer.sv`
- [ ] `rtl/neural/prediction_heads.sv` — 6× horizon head pipelines
- [ ] `tb/neural/tb_prediction_heads.sv`
- [ ] `rtl/neural/light_tcn_top.sv` — full neural branch with FSM controller
- [ ] `tb/neural/tb_light_tcn_top.sv`

## Phase 3 — Feature Extraction (42 aug features on PL)

- [ ] `rtl/features/circ_buffer.sv` — 1440-deep circular BRAM buffer
- [ ] `tb/features/tb_circ_buffer.sv`
- [ ] `rtl/features/rolling_stats.sv` — incremental mean/std (13 features)
- [ ] `rtl/features/rolling_range.sv` — min/max tracking (3 features)
- [ ] `rtl/features/ema_engine.sv` — 3× EMA filters
- [ ] `rtl/features/autocorr_engine.sv` — 4× rolling Pearson correlation
- [ ] `rtl/features/cyclic_time.sv` — sin/cos time encoding (6 features)
- [ ] `rtl/features/last_vals_and_deltas.sv` — 5+4 features
- [ ] `rtl/features/power_stats.sv` — 4 long-range running averages
- [ ] `rtl/features/aug_feature_top.sv` — 42-feature aggregator
- [ ] `tb/features/tb_aug_feature_top.sv`

## Phase 4 — Tree Ensemble Accelerator

- [ ] `tb/golden/tree_export.py` — extract HistGBM → binary format
- [ ] `rtl/trees/tree_node_fetch.sv` — AXI DDR reader + BRAM node cache
- [ ] `rtl/trees/tree_traversal.sv` — single-tree walker FSM
- [ ] `rtl/trees/ensemble_accumulator.sv` — sum leaves across trees × horizons
- [ ] `rtl/trees/tree_ensemble_top.sv`
- [ ] `tb/trees/tb_tree_traversal.sv`
- [ ] `tb/trees/tb_tree_ensemble_top.sv`

## Phase 5 — System Integration

- [ ] `rtl/top/weight_loader.sv` — boot-time weight load from DDR → BRAM
- [ ] `rtl/top/hybrid_forecaster_top.sv` — full pipeline FSM
- [ ] `tb/top/tb_hybrid_forecaster_top.sv`

## Phase 6 — Verification

- [ ] `tb/golden/golden_gen.py` — dump per-layer INT8 activations from Python
- [ ] End-to-end neural branch matches Python quantized model
- [ ] Tree ensemble matches sklearn predict()
- [ ] Full system test with real power sequence
