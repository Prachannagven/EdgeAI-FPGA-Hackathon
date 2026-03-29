#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

# Keep the benchmark single-threaded unless the user overrides externally.
for env_name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(env_name, "1")

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tb.golden.artifact_paths import INT16_META_JSON, INT16_WEIGHTS_NPZ
from tb.golden.gen_stream_eval_vectors import compute_aug_features, integer_forward_from_int


CSV_PATH = ROOT / "data" / "household_clean.csv"
ROLLING_WIN = 1440
T_LEN = 64
Q_TCN_SCALE = 1 << 11


@dataclass
class BenchmarkResult:
    windows: int
    warmup: int
    repeats: int
    cpu_freq_hz: float
    cpu_freq_source: str
    mean_us: float
    median_us: float
    min_us: float
    max_us: float
    p95_us: float
    mean_cycles: int
    median_cycles: int
    min_cycles: int
    max_cycles: int
    p95_cycles: int


def clip_i16(v: float) -> int:
    return max(-32768, min(32767, int(round(v))))


def load_csv_data(max_rows: int) -> tuple[list[float], list[datetime]]:
    power, timestamps = [], []
    with open(CSV_PATH) as f:
        for idx, row in enumerate(csv.DictReader(f)):
            if idx >= max_rows:
                break
            power.append(float(row["Global_active_power"]))
            timestamps.append(datetime.strptime(row["Timestamp"], "%Y-%m-%d %H:%M:%S"))
    return power, timestamps


def build_benchmark_inputs(window_count: int) -> list[tuple[np.ndarray, np.ndarray]]:
    needed_rows = ROLLING_WIN + T_LEN + window_count + 8
    power_kw, timestamps = load_csv_data(max_rows=needed_rows)
    power_arr = np.array(power_kw, dtype=np.float64)

    if len(power_arr) < ROLLING_WIN + T_LEN + window_count:
        raise RuntimeError("Not enough CSV rows to build CPU benchmark inputs")

    first_send = ROLLING_WIN
    z_int16: list[int] = []
    for abs_idx in range(first_send, len(power_arr)):
        hist = power_arr[abs_idx - ROLLING_WIN : abs_idx]
        mu = hist.mean()
        sig = hist.std() + 1e-6
        z = (power_arr[abs_idx] - mu) / sig
        z_int16.append(clip_i16(z * Q_TCN_SCALE))

    bench_inputs: list[tuple[np.ndarray, np.ndarray]] = []
    for bench_idx in range(window_count):
        end_rel = bench_idx + T_LEN - 1
        end_abs = first_send + end_rel
        window = np.array(z_int16[bench_idx : bench_idx + T_LEN], dtype=np.int64)
        ts = timestamps[end_abs]
        ts_tuple = (
            ts.month,
            ts.day,
            ts.hour,
            ts.minute,
            ts.weekday(),
            ts.isocalendar()[1],
        )
        p_last = int(window[-1])
        delta_last = int(window[-1] - window[-2])
        delta_pp = int(window[-3] - window[-4])
        aug = compute_aug_features(window, ts_tuple, p_last, delta_last, delta_pp)
        bench_inputs.append((window, aug))

    return bench_inputs


def set_affinity(cpu: int | None) -> str:
    if cpu is None or not hasattr(os, "sched_setaffinity"):
        return "not set"

    try:
        os.sched_setaffinity(0, {cpu})
        return f"cpu{cpu}"
    except OSError as exc:
        return f"failed ({exc})"


def get_cpu_freq_hz(cpu: int | None, override_ghz: float | None) -> tuple[float, str]:
    if override_ghz is not None:
        return override_ghz * 1e9, "override"

    cpu_idx = 0 if cpu is None else cpu
    cpufreq_path = Path(f"/sys/devices/system/cpu/cpu{cpu_idx}/cpufreq/scaling_cur_freq")
    if cpufreq_path.exists():
        raw_khz = float(cpufreq_path.read_text().strip())
        return raw_khz * 1000.0, str(cpufreq_path)

    with open("/proc/cpuinfo") as f:
        for line in f:
            if line.lower().startswith("cpu mhz"):
                mhz = float(line.split(":", 1)[1].strip())
                return mhz * 1e6, "/proc/cpuinfo"

    raise RuntimeError("Unable to determine CPU frequency; pass --cpu-ghz")


def percentile_ns(values_ns: list[int], pct: float) -> int:
    if not values_ns:
        raise ValueError("percentile on empty list")
    ordered = sorted(values_ns)
    index = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[index]


def run_benchmark(
    qweights: dict,
    scales: dict,
    bench_inputs: list[tuple[np.ndarray, np.ndarray]],
    warmup: int,
    repeats: int,
) -> list[int]:
    timings_ns: list[int] = []

    warmup_inputs = bench_inputs[: min(len(bench_inputs), max(1, warmup))]
    for window, aug in warmup_inputs:
        integer_forward_from_int(qweights, scales, window, aug)

    for _ in range(repeats):
        for window, aug in bench_inputs:
            t0 = time.perf_counter_ns()
            integer_forward_from_int(qweights, scales, window, aug)
            t1 = time.perf_counter_ns()
            timings_ns.append(t1 - t0)

    return timings_ns


def summarize(timings_ns: list[int], cpu_freq_hz: float, window_count: int, warmup: int, repeats: int, freq_source: str) -> BenchmarkResult:
    mean_ns = statistics.fmean(timings_ns)
    median_ns = statistics.median(timings_ns)
    min_ns = min(timings_ns)
    max_ns = max(timings_ns)
    p95_ns = percentile_ns(timings_ns, 95.0)

    def ns_to_cycles(ns: float) -> int:
        return int(round((ns * 1e-9) * cpu_freq_hz))

    return BenchmarkResult(
        windows=window_count,
        warmup=warmup,
        repeats=repeats,
        cpu_freq_hz=cpu_freq_hz,
        cpu_freq_source=freq_source,
        mean_us=mean_ns / 1000.0,
        median_us=median_ns / 1000.0,
        min_us=min_ns / 1000.0,
        max_us=max_ns / 1000.0,
        p95_us=p95_ns / 1000.0,
        mean_cycles=ns_to_cycles(mean_ns),
        median_cycles=ns_to_cycles(median_ns),
        min_cycles=ns_to_cycles(min_ns),
        max_cycles=ns_to_cycles(max_ns),
        p95_cycles=ns_to_cycles(p95_ns),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure CPU inference latency for the deployed INT16 path")
    parser.add_argument("--windows", type=int, default=128, help="Number of inference windows to benchmark")
    parser.add_argument("--warmup", type=int, default=16, help="Warmup inferences before timing")
    parser.add_argument("--repeats", type=int, default=5, help="How many times to repeat the benchmark set")
    parser.add_argument("--cpu", type=int, default=0, help="CPU core to pin to on Linux")
    parser.add_argument("--cpu-ghz", type=float, default=None, help="Override CPU frequency used for cycle conversion")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of human-readable output")
    args = parser.parse_args()

    affinity_status = set_affinity(args.cpu)
    cpu_freq_hz, freq_source = get_cpu_freq_hz(args.cpu, args.cpu_ghz)

    qnpz = np.load(INT16_WEIGHTS_NPZ)
    qweights = {k: qnpz[k] for k in qnpz.files}
    with open(INT16_META_JSON) as f:
        scales = json.load(f)

    bench_inputs = build_benchmark_inputs(args.windows)
    timings_ns = run_benchmark(qweights, scales, bench_inputs, args.warmup, args.repeats)
    result = summarize(timings_ns, cpu_freq_hz, args.windows, args.warmup, args.repeats, freq_source)

    if args.json:
        payload = asdict(result)
        payload["affinity"] = affinity_status
        print(json.dumps(payload, indent=2))
        return 0

    print("CPU inference latency benchmark")
    print(f"  affinity         : {affinity_status}")
    print(f"  frequency source : {freq_source}")
    print(f"  cpu frequency    : {cpu_freq_hz / 1e9:.6f} GHz")
    print(f"  windows          : {args.windows}")
    print(f"  warmup           : {args.warmup}")
    print(f"  repeats          : {args.repeats}")
    print(f"  samples timed    : {len(timings_ns)}")
    print()
    print(f"  mean latency     : {result.mean_us:.3f} us  ({result.mean_cycles} cycles)")
    print(f"  median latency   : {result.median_us:.3f} us  ({result.median_cycles} cycles)")
    print(f"  p95 latency      : {result.p95_us:.3f} us  ({result.p95_cycles} cycles)")
    print(f"  min latency      : {result.min_us:.3f} us  ({result.min_cycles} cycles)")
    print(f"  max latency      : {result.max_us:.3f} us  ({result.max_cycles} cycles)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())