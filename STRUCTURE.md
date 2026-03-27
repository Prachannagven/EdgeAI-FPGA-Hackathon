 # RTL Inference Engine Structure

## Mermaid Block Diagram

```mermaid
flowchart TD
  A[system_top_ps_pl<br/>Vivado top wrapper]
  A0[system_top_ps_pl_ref<br/>legacy Verilog wrapper] --> B
  A --> B[system_top]

  B --> C[axi_lite_ctrl]
  B --> D[aug_feature_compute]
  B --> E[inference_top]

  E --> F[tcn_backbone_shared]
  F --> G[temporal_block_fast<br/>Block 0]
  G --> G1[mac_array]
  G1 --> G2[mac × N_PAR]

  F --> H[temporal_block_rt<br/>shared Block 1/2]
  H --> H1[mac_array]
  H1 --> H2[mac × N_PAR]

  F --> I[avg_pool]
  E --> J[aug_feature_concat]
  E --> K[fnn_head]

  K --> L[linear_layer L0<br/>88 → 128, ReLU]
  L --> Lm[mac]
  K --> M[linear_layer L1<br/>128 → 128, ReLU]
  M --> Mm[mac]
  K --> N[linear_layer L2<br/>128 → 7, no ReLU]
  N --> Nm[mac]
```

- **Vivado top module (recommended):** `system_top_ps_pl` (`rtl/top/system_top_ps_pl.sv`)
  - `system_top` (`rtl/top/system_top.sv`)
    - `axi_lite_ctrl` (`rtl/top/axi_lite_ctrl.sv`)
      - AXI4-Lite register interface for PS control, status, feature/result readback
    - `aug_feature_compute` (`rtl/features/aug_feature_compute.sv`)
      - Builds 24 augmented features + streams 64-sample window to TCN
    - `inference_top` (`rtl/top/inference_top.sv`)
      - `tcn_backbone_shared` (`rtl/neural/tcn_backbone_shared.sv`)
        - `temporal_block_fast` (`rtl/neural/temporal_block_fast.sv`)  *(Block 0)*
          - `mac_array` (`rtl/primitives/mac_array.sv`)
            - `mac` (`rtl/primitives/mac.sv`) × `N_PAR`
        - `temporal_block_rt` (`rtl/neural/temporal_block_rt.sv`)  *(shared Block 1/2 engine)*
          - `mac_array` (`rtl/primitives/mac_array.sv`)
            - `mac` (`rtl/primitives/mac.sv`) × `N_PAR`
        - `avg_pool` (`rtl/blocks/avg_pool.sv`)
      - `aug_feature_concat` (`rtl/features/aug_feature_concat.sv`)
      - `fnn_head` (`rtl/neural/fnn_head.sv`)
        - `linear_layer` (`rtl/blocks/linear_layer.sv`)  *(Layer 0: 88 → 128, ReLU)*
          - `mac` (`rtl/primitives/mac.sv`)
        - `linear_layer` (`rtl/blocks/linear_layer.sv`)  *(Layer 1: 128 → 128, ReLU)*
          - `mac` (`rtl/primitives/mac.sv`)
        - `linear_layer` (`rtl/blocks/linear_layer.sv`)  *(Layer 2: 128 → 7, no ReLU)*
          - `mac` (`rtl/primitives/mac.sv`)
    - **Internal weight memory path (default):**
      - In `system_top`, when `USE_INTERNAL_WEIGHT_MEM=1`, all TCN/FNN weights and biases are stored in internal BRAM arrays and loaded from `.hex` files.

- **Alternative Vivado wrapper (legacy compatibility):** `system_top_ps_pl_ref` (`rtl/top/system_top_ps_pl_ref.v`)
  - Verilog shim for older Vivado module-reference flow
  - Instantiates the same `system_top`, so the downstream hierarchy is identical

- **Package used across compute modules:** `nn_pkg` (`rtl/pkg/nn_pkg.sv`)
  - Fixed-point helpers (`sat16`, `q_round_shift_sat16`, etc.)

- **Modules present in repo but not in this final default hierarchy:**
  - `tcn_backbone_fast.sv`, `causal_conv1d.sv`, `residual_add.sv`, `input_shift_reg.sv`, `weight_bram.sv`, `axi_lite_weight_loader.sv`, `relu.sv`