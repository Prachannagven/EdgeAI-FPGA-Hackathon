# Inference Latency Notes

This note summarizes the measured FPGA inference latency for the deployed RTL path, gives a simple GPU estimate, and includes a code-backed CPU timing measurement.

## What Was Measured

The latency measurement was taken with the dedicated cocotb test on `system_top_stream_pl`, so SPI transfer time is excluded.

Run it with:

```bash
/home/ppal/Documents/Code/boo/EdgeAI-FPGA-Hackathon/.venv/bin/python tb/cocotb/run_cocotb.py --latency
```

Measured values from the current RTL:

- `last_input -> trigger`: `68` cycles
- `trigger -> feat_done`: `216` cycles
- `trigger -> core_y_valid`: `545331` cycles
- `trigger -> start`: `545332` cycles
- `last_input -> start`: `545400` cycles

At the current `100 MHz` system clock, the main result is:

- FPGA inference core latency, excluding SPI: `545331 cycles`
- FPGA inference core time, excluding SPI: `5.45331 ms`

If you want one headline number for the FPGA, use:

- `545331 cycles per inference`
- `5.45 ms per inference at 100 MHz`

## GPU Estimate

The deployed model performs about `3,977,088` multiply-accumulate operations per inference.

An idealized GPU cycle estimate is:

```text
gpu_cycles ~= ceil(total_ops / effective_parallel_mac_per_cycle)
```

Example lower-bound estimates for a `1.5 GHz` GPU:

- If the GPU sustains `4096` effective INT16 MACs per cycle: about `971 cycles`, about `0.647 us`
- If the GPU sustains `8192` effective INT16 MACs per cycle: about `486 cycles`, about `0.324 us`
- If the GPU sustains `16384` effective INT16 MACs per cycle: about `243 cycles`, about `0.162 us`

These are compute-only lower bounds, not realistic end-to-end batch-1 latency numbers.

## CPU Measurement

The repo now includes a CPU benchmark script for the deployed INT16 forward path:

```bash
/home/ppal/Documents/Code/boo/EdgeAI-FPGA-Hackathon/.venv/bin/python tools/measure_cpu_latency.py --windows 64 --warmup 8 --repeats 3
```

What it measures:

- real wall-clock execution time for `integer_forward_from_int(...)`
- using precomputed deployed-style INT16 windows and augmented features
- pinned to one CPU core when Linux affinity is available
- cycles derived from the active CPU frequency exposed by the kernel

Measured result on the current machine:

- CPU core used: `cpu0`
- CPU frequency used for cycle conversion: `3.747592 GHz`
- samples timed: `192`
- mean latency: `79,526.456 us`, `298,032,709 cycles`
- median latency: `78,642.997 us`, `294,721,866 cycles`
- p95 latency: `81,134.579 us`, `304,059,299 cycles`
- min latency: `76,841.503 us`, `287,970,602 cycles`
- max latency: `127,755.553 us`, `478,775,688 cycles`

This is a measurement of the current Python/NumPy integer reference path on CPU, not a hand estimate and not a highly optimized C/C++ inference kernel.

## Practical Comparison

For this small model, a real GPU often runs slower than the compute-only bound because kernel launch overhead, memory traffic, and low batch size matter more than raw arithmetic throughput.

A practical batch-1 GPU latency for this workload is often more like `10 us` to `50 us`, which corresponds to about:

- `15000` to `75000` GPU cycles at `1.5 GHz`

So the fair comparison is:

- FPGA measured inference latency: `545331 cycles`, `5.45 ms @ 100 MHz`
- GPU ideal compute bound: `243` to `971 cycles`, `0.16 us` to `0.65 us @ 1.5 GHz`
- GPU more practical small-batch latency estimate: `15000` to `75000 cycles`, `10 us` to `50 us @ 1.5 GHz`
- CPU measured median latency with the provided benchmark code: `294,721,866 cycles`, `78.643 ms @ 3.747592 GHz`

## Recommendation

If you need one concise comparison for slides or a report:

- FPGA: `545331 cycles`, `5.45 ms`, measured in RTL simulation, SPI excluded
- GPU: best-case compute estimate under `1 us`, but practical batch-1 latency is more likely in the `10 us` to `50 us` range on a modern GPU
- CPU: `294,721,866 cycles`, `78.643 ms`, measured with `tools/measure_cpu_latency.py` on the current machine

If you later pick a specific GPU model, the GPU estimate should be recomputed using that processor's actual clock and observed batch-1 inference latency.