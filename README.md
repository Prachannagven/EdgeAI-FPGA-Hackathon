# EdgeAI FPGA Hackathon

INT16 temporal convolution network inference pipeline for household power forecasting, targeting a Zynq-style PS/PL flow with both simulation and FPGA I/O hooks.

The project currently contains:

- Python model, preprocessing, and quantization flow in `src/`
- SystemVerilog RTL for the deployed inference path in `rtl_final/`
- Testbenches and golden-vector generators in `tb/`
- PS-side UART bridge code in `ps/`
- Host-side runners in `tools/`
- Quantized weights and exported metadata in `weights/`

Latency summary:

- a short measured latency note is in `inference_latency.md`
- current non-SPI FPGA inference latency is `545331 cycles` = `5.45 ms @ 100 MHz`
- the same note includes a GPU estimate and a code-backed CPU timing measurement for comparison

## Current State

The deployed RTL path is functionally aligned with the Python INT16 golden model.

- The strict deterministic SPI top-level testbench now matches exactly through:
	- replayed TCN input
	- Block 0 output
	- Block 1 output
	- Block 2 output
	- augmented features
	- average pool output
	- final 7-head prediction output
- The cocotb SPI regression reports `RTL vs Python Golden = 0.0` on all 7 heads for the current streamed run.
- The main aug-feature scaling bug in the deployed path has been fixed in `rtl_final/top/system_top_stream.sv`.

## Accuracy Snapshot

There are two different accuracy numbers in this repo, and they measure different things:

- `RTL vs Python Golden`
	- This is a functional equivalence check.
	- Expected value is `0.0` if the RTL reproduces the deployed INT16 golden exactly.
- `MAE vs Actual Future Mean (kW)`
	- This is model accuracy against real dataset targets.
	- It can be nonzero even when RTL and Python golden match exactly.

Current verified numbers:

- Offline quantized INT16 reference over the larger evaluation set:
	- mean MAE about `0.2275 kW`
	- source: `weights/quantized_weights/quantization_results.json`
- Current cocotb streamed regression over the default contiguous slice (`--windows 200`):
	- `RTL vs Python Golden` mean: `0.0`
	- streamed MAE: about `0.3750 kW`
- Pure Python deployment-style evaluation over the same preprocessing path but a larger contiguous slice (`2000` streamed samples):
	- mean MAE about `0.2260 kW`
	- this is effectively the same as the offline INT16 reference

The difference between the `200`-sample cocotb MAE and the larger offline/deployment-style MAE is mainly sample-selection noise from a short contiguous slice near the start of the valid stream, not an RTL mismatch and not a proven preprocessing error.

## Key Architecture

### Deployed path

`system_top_spi`
-> `system_top_stream_pl`
-> `system_top_stream`
-> `stream_proto_ctrl`
-> `aug_feature_compute`
-> `inference_top`
-> TCN backbone + pool + concat + FNN head

### Main RTL areas

- `rtl_final/features/aug_feature_compute.sv`
	- computes timestamp, delta, lag, and window-stat augmentation features from the streamed normalized window
- `rtl_final/neural/tcn_backbone_shared.sv`
	- shared TCN backbone implementation
- `rtl_final/top/inference_top.sv`
	- top-level INT16 inference pipeline
- `rtl_final/top/system_top_stream.sv`
	- active deployed stream wrapper and parameter wiring
- `rtl_final/top/system_top_spi.sv`
	- SPI-facing system top

### Python side

- `src/models/tcn.py`
	- training/inference model definition and preprocessing helpers
- `src/quantization/quantize_tcnlite.py`
	- BN folding, calibration, INT16/INT8 export, integer-only evaluation
- `tb/golden/gen_spi_vectors.py`
	- SPI test vector and debug dump generation
- `tb/cocotb/test_spi_mae.py`
	- end-to-end streamed SPI validation and MAE reporting

## Verified Test Status

Current verified status from recent debug work:

- `mac`: pass
- `spi_slave`: pass
- `avg_pool`: pass
- `linear_layer`: pass
- `aug_feature_compute`: pass
- `stream_proto_ctrl`: pass
- `inference_top`: pass
- `system_top_spi`: strict first-inference comparison pass

For the top-level deterministic SPI testbench, the first clean inference matches the golden reference exactly.

## How To Run

### Python / cocotb regression

Use the project virtual environment:

```bash
/home/ppal/Documents/Code/boo/EdgeAI-FPGA-Hackathon/.venv/bin/python tb/cocotb/run_cocotb.py --windows 200
```

Useful note:

- the cocotb wrapper now scrubs conflicting Xilinx runtime library paths before launching Verilator
- if Verilator crashes after `$finish` but `sim_build/results.xml` shows a passing test, the runner treats that as success

### Non-SPI inference latency check

```bash
/home/ppal/Documents/Code/boo/EdgeAI-FPGA-Hackathon/.venv/bin/python tb/cocotb/run_cocotb.py --latency
```

This runs the direct latency measurement on `system_top_stream_pl`, excluding SPI transfer time.

### CPU inference timing check

```bash
/home/ppal/Documents/Code/boo/EdgeAI-FPGA-Hackathon/.venv/bin/python tools/measure_cpu_latency.py --windows 64 --warmup 8 --repeats 3
```

This benchmarks the deployed INT16 Python/NumPy reference path on CPU and reports measured time plus cycle counts using the active CPU frequency.

### Deterministic SPI top-level testbench with XSIM

```bash
source /tools/Xilinx/Vivado/2019.2/settings64.sh
bash tb/scripts/sim_spi_tb.sh
```

This is the best debug path when checking internal stage-by-stage alignment.

### Regenerate quantized weights

```bash
/home/ppal/Documents/Code/boo/EdgeAI-FPGA-Hackathon/.venv/bin/python -m src.quantization.quantize_tcnlite \
	--checkpoint weights/model_weights/tcnn_lite_20260329_050123/best_model.pt \
	--shared-backbone-constraints \
	--save-dir weights/quantized_weights
```

### Regenerate SPI golden vectors

```bash
/home/ppal/Documents/Code/boo/EdgeAI-FPGA-Hackathon/.venv/bin/python tb/golden/gen_spi_vectors.py \
	--weights-npz weights/quantized_weights/tcnlite_int16.npz \
	--meta weights/quantized_weights/tcnlite_int16_meta.json \
	--out-dir weights/quantized_weights/golden/spi_eval \
	--n-samples 180 --seed 42 --checkpoints 63
```

## Known Limitations

- Training code still contains both legacy and deployed preprocessing helpers.
- The deployed stream path uses 1440-sample rolling z-score normalization per sample before streaming.
- The deployed aug-feature path computes features from the streamed normalized 64-sample window.
- Recent pure Python deployment-style evaluation over a large contiguous slice shows that this deployed preprocessing path can match the offline INT16 MAE closely; the short cocotb MAE inflation is mainly a small-slice evaluation effect.
- Vivado XSIM 2019.2 may report a cosmetic crash after `$finish`.
- Many generated simulator artifacts are already tracked in git, so `.gitignore` only prevents new untracked clutter; it does not hide already tracked files.

## Practical Summary

If you want the shortest truthful summary of the repo right now:

- the RTL is now matching the deployed Python INT16 golden model exactly
- the project has a working deterministic top-level SPI debug flow
- the quantized model export is healthy and the offline INT16 accuracy is good
- the remaining work is mostly around evaluation hygiene, larger streamed regression coverage, and repository cleanup rather than a hard RTL correctness bug
