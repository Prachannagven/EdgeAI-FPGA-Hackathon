#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import queue
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RTL_DIR = ROOT / "rtl_final"
RESULTS_XML = ROOT / "sim_build" / "results.xml"

sys.path.insert(0, str(ROOT))

from tb.golden.artifact_paths import (
    INT16_META_JSON,
    INT16_WEIGHTS_NPZ,
    SPI_EVAL_DIR,
    STREAM_EVAL_DIR,
)
from tb.golden.gen_stream_eval_vectors import (
    compute_aug_features,
    integer_forward_from_int,
)

try:
    import cocotb
    from cocotb.clock import Clock
    from cocotb.triggers import ClockCycles, RisingEdge, Timer
    from cocotb.utils import get_sim_time
except ImportError:
    cocotb = None
    Clock = None
    ClockCycles = None
    RisingEdge = None
    Timer = None
    get_sim_time = None


ROLLING_WIN = 1440
Q_TCN_SCALE = 1 << 11
Q_OUT_SCALE = float(1 << 12)
HORIZONS_MIN = [1, 10, 30, 60, 360, 720, 1440]
D_OUT = len(HORIZONS_MIN)
T_LEN = 64
SYS_CLK_NS = 10
SPI_HALF_NS = 250


@dataclass
class LiveConfig:
    windows: int
    csv_path: Path
    heads: list[int]
    tail_points: int
    refresh_every: int
    enable_plot: bool
    save_figure: Path | None
    save_csv: Path | None
    banked: bool
    waves: bool

    @classmethod
    def from_env(cls) -> "LiveConfig":
        heads = _parse_heads(os.environ.get("EDGEAI_LIVE_HEADS", "0,3,6"))
        save_figure_raw = os.environ.get("EDGEAI_LIVE_SAVE_FIGURE", "")
        save_csv_raw = os.environ.get("EDGEAI_LIVE_SAVE_CSV", "")
        return cls(
            windows=int(os.environ.get("EDGEAI_LIVE_WINDOWS", "200")),
            csv_path=Path(
                os.environ.get(
                    "EDGEAI_LIVE_CSV", str(ROOT / "data" / "household_clean.csv")
                )
            ),
            heads=heads,
            tail_points=max(16, int(os.environ.get("EDGEAI_LIVE_TAIL", "120"))),
            refresh_every=max(1, int(os.environ.get("EDGEAI_LIVE_REFRESH", "4"))),
            enable_plot=os.environ.get("EDGEAI_LIVE_ENABLE_PLOT", "1") == "1",
            save_figure=Path(save_figure_raw) if save_figure_raw else None,
            save_csv=Path(save_csv_raw) if save_csv_raw else None,
            banked=os.environ.get("EDGEAI_LIVE_BANKED", "1") == "1",
            waves=os.environ.get("EDGEAI_LIVE_WAVES", "0") == "1",
        )


@dataclass
class LiveSample:
    abs_idx: int
    timestamp: datetime
    pred_ints: list[int]
    py_ints: list[int]
    targets_kw: list[float]
    pred_latency_ns: int | None
    pred_emit_ns: int | None

    @property
    def pred_kw(self) -> list[float]:
        return [value / Q_OUT_SCALE for value in self.pred_ints]


def _plot_worker(queue_in: mp.queues.Queue, config: LiveConfig) -> None:
    try:
        import matplotlib

        if not config.enable_plot or not os.environ.get("DISPLAY"):
            matplotlib.use("Agg")

        import matplotlib.pyplot as plt
    except ImportError:
        return

    interactive = config.enable_plot and bool(os.environ.get("DISPLAY"))
    if interactive:
        plt.ion()

    fig, (ax_series, ax_mae, ax_latency) = plt.subplots(
        3,
        1,
        figsize=(13, 9),
        gridspec_kw={"height_ratios": [2.6, 1.2, 1.0]},
    )
    fig.suptitle("EdgeAI RTL live monitor", fontsize=14, y=0.988)
    summary_text = fig.text(
        0.015,
        0.945,
        "",
        ha="left",
        va="top",
        fontsize=9,
        family="monospace",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "alpha": 0.9,
            "edgecolor": "#c7c7c7",
        },
    )
    fig.subplots_adjust(top=0.80, bottom=0.07, left=0.08, right=0.98, hspace=0.55)
    if interactive:
        plt.show(block=False)

    while True:
        try:
            message = queue_in.get(timeout=0.1)
        except queue.Empty:
            if interactive:
                plt.pause(0.05)
            continue

        kind = message.get("kind")
        if kind == "close":
            if config.save_figure is not None:
                config.save_figure.parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(config.save_figure, dpi=140, bbox_inches="tight")
            plt.close(fig)
            return
        if kind != "update":
            continue

        samples = [LiveSample(**sample) for sample in message["samples"]]
        overall_mae = message["overall_mae"]
        rtl_py_mean_abs = message["rtl_py_mean_abs"]
        mean_latency_us = message["mean_latency_us"]
        mean_gap_us = message["mean_gap_us"]

        if not samples:
            continue

        recent = samples[-config.tail_points :]
        x_axis = list(range(len(samples) - len(recent), len(samples)))

        ax_series.clear()
        for head in config.heads:
            pred_series = [sample.pred_kw[head] for sample in recent]
            tgt_series = [sample.targets_kw[head] for sample in recent]
            label = f"t+{HORIZONS_MIN[head]}m"
            ax_series.plot(x_axis, pred_series, linewidth=2.0, label=f"RTL {label}")
            ax_series.plot(
                x_axis,
                tgt_series,
                linewidth=1.3,
                linestyle="--",
                label=f"Target {label}",
            )
        ax_series.set_title("RTL predictions vs future targets")
        ax_series.set_xlabel("Inference index")
        ax_series.set_ylabel("kW")
        ax_series.grid(alpha=0.25)
        ax_series.legend(ncol=2, fontsize=8, loc="upper left")

        ax_mae.clear()
        mae_by_head = []
        for head in range(D_OUT):
            errors = [
                abs(sample.pred_kw[head] - sample.targets_kw[head])
                for sample in samples
            ]
            mae_by_head.append(float(np.mean(errors)) if errors else 0.0)
        labels = [f"{h}m" for h in HORIZONS_MIN]
        ax_mae.bar(labels, mae_by_head, color="#2a6f97")
        ax_mae.set_title("Running MAE by horizon")
        ax_mae.set_ylabel("kW")
        ax_mae.grid(axis="y", alpha=0.25)

        ax_latency.clear()
        latency_us = [
            sample.pred_latency_ns / 1000.0
            for sample in samples
            if sample.pred_latency_ns is not None
        ]
        if latency_us:
            plot_lat = latency_us[-config.tail_points :]
            x_lat = list(range(len(latency_us) - len(plot_lat), len(latency_us)))
            ax_latency.plot(x_lat, plot_lat, color="#bc4749", linewidth=1.8)
        ax_latency.set_title("Prediction latency")
        ax_latency.set_xlabel("Prediction index")
        ax_latency.set_ylabel("us")
        ax_latency.grid(alpha=0.25)

        summary_lines = [
            f"predictions      : {len(samples)}",
            f"overall_mae_kw   : {(overall_mae if overall_mae is not None else float('nan')):.4f}",
            f"rtl_vs_py_absint : {rtl_py_mean_abs:.2f}",
            f"avg_latency_us   : {(mean_latency_us if mean_latency_us is not None else float('nan')):.2f}",
            f"avg_gap_us       : {(mean_gap_us if mean_gap_us is not None else float('nan')):.2f}",
        ]
        summary_text.set_text("\n".join(summary_lines))
        fig.canvas.draw_idle()
        try:
            fig.canvas.flush_events()
        except Exception:
            pass
        if interactive:
            plt.pause(0.001)


class LiveFigure:
    def __init__(self, config: LiveConfig):
        self.config = config
        self.enabled = config.enable_plot or config.save_figure is not None
        self.process = None
        self.queue = None
        if not self.enabled:
            return

        ctx = mp.get_context("spawn")
        self.queue = ctx.Queue()
        self.process = ctx.Process(
            target=_plot_worker,
            args=(self.queue, config),
            daemon=True,
        )
        self.process.start()

    def update(
        self,
        samples: list[LiveSample],
        overall_mae: float | None,
        rtl_py_mean_abs: float,
        mean_latency_us: float | None,
        mean_gap_us: float | None,
    ) -> None:
        if not self.enabled or not samples:
            return
        assert self.queue is not None
        self.queue.put(
            {
                "kind": "update",
                "samples": [sample.__dict__.copy() for sample in samples],
                "overall_mae": overall_mae,
                "rtl_py_mean_abs": rtl_py_mean_abs,
                "mean_latency_us": mean_latency_us,
                "mean_gap_us": mean_gap_us,
            }
        )

    def finalize(self) -> None:
        if not self.enabled:
            return
        if self.queue is not None:
            self.queue.put({"kind": "close"})
        if self.process is not None:
            self.process.join(timeout=5.0)
            if self.process.is_alive():
                self.process.terminate()


def _parse_heads(raw: str) -> list[int]:
    heads = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        value = int(token)
        if value < 0 or value >= D_OUT:
            raise ValueError(f"Head index out of range: {value}")
        if value not in heads:
            heads.append(value)
    return heads or [0, 3, 6]


def gather_sv_files() -> list[str]:
    pkg = sorted(RTL_DIR.glob("pkg/*.sv"))
    rest = sorted(
        path
        for path in RTL_DIR.rglob("*.sv")
        if "pkg" not in path.parts and path.stem != "synth_wrapper"
    )
    return [str(path) for path in pkg + rest]


def _scrub_xilinx_runtime_env() -> None:
    ld_library_path = os.environ.get("LD_LIBRARY_PATH")
    if not ld_library_path:
        return
    kept_entries = [
        entry
        for entry in ld_library_path.split(":")
        if entry
        and "Xilinx" not in entry
        and "Vitis" not in entry
        and "Vivado" not in entry
    ]
    if kept_entries:
        os.environ["LD_LIBRARY_PATH"] = ":".join(kept_entries)
    else:
        os.environ.pop("LD_LIBRARY_PATH", None)


def _results_xml_passed(results_xml: Path) -> bool:
    if not results_xml.exists():
        return False
    try:
        root = ET.parse(results_xml).getroot()
    except ET.ParseError:
        return False
    testcases = root.findall(".//testcase")
    if not testcases:
        return False
    return all(
        tc.find("failure") is None and tc.find("error") is None for tc in testcases
    )


def clip_i16(value: float) -> int:
    return max(-32768, min(32767, int(round(value))))


def pack_word(timestamp_48: int, sample_i16: int) -> int:
    return ((timestamp_48 & 0xFFFF_FFFF_FFFF) << 16) | (sample_i16 & 0xFFFF)


def make_timestamp_48(dt: datetime) -> int:
    return (
        (dt.month & 0xFF) << 40
        | (dt.day & 0xFF) << 32
        | (dt.hour & 0xFF) << 24
        | (dt.minute & 0xFF) << 16
        | (dt.weekday() & 0xFF) << 8
        | (dt.isocalendar()[1] & 0xFF)
    )


def unpack_pred(pred_112: int) -> list[int]:
    out = []
    for index in range(D_OUT):
        value = (pred_112 >> (16 * (D_OUT - 1 - index))) & 0xFFFF
        if value >= 0x8000:
            value -= 0x10000
        out.append(value)
    return out


def unpack_timestamp(miso_168: int) -> int:
    return miso_168 & 0xFFFF_FFFF_FFFF


def load_csv_data(csv_path: Path, max_rows: int) -> tuple[list[float], list[datetime]]:
    power, timestamps = [], []
    with csv_path.open() as handle:
        reader = csv.DictReader(handle)
        for index, row in enumerate(reader):
            if max_rows and index >= max_rows:
                break
            power.append(float(row["Global_active_power"]))
            timestamps.append(datetime.strptime(row["Timestamp"], "%Y-%m-%d %H:%M:%S"))
    return power, timestamps


def compute_targets(power_arr: np.ndarray, abs_idx: int) -> list[float] | None:
    max_horizon = max(HORIZONS_MIN)
    future = power_arr[abs_idx + 1 : abs_idx + max_horizon + 1]
    if len(future) < max_horizon:
        return None
    return [
        float(future[0]),
        float(future[:10].mean()),
        float(future[:30].mean()),
        float(future[:60].mean()),
        float(future[:360].mean()),
        float(future[:720].mean()),
        float(future[:1440].mean()),
    ]


async def spi_transaction_168(dut, word_64: int) -> int:
    dut.spi_cs_n.value = 0
    await Timer(SPI_HALF_NS, unit="ns")
    frame = 0
    for index in range(168):
        bit = (word_64 >> (167 - index)) & 1 if index >= 104 else 0
        dut.spi_mosi.value = bit
        dut.spi_sclk.value = 1
        await Timer(SPI_HALF_NS, unit="ns")
        frame = (frame << 1) | int(dut.spi_miso.value)
        dut.spi_sclk.value = 0
        await Timer(SPI_HALF_NS, unit="ns")
    dut.spi_cs_n.value = 1
    dut.spi_mosi.value = 0
    await Timer(2 * SPI_HALF_NS, unit="ns")
    return frame


async def wait_for_inference(dut, timeout_clk: int = 1_000_000) -> bool:
    for _ in range(timeout_clk):
        await RisingEdge(dut.clk)
        try:
            if int(dut.pred_valid.value) == 1:
                await ClockCycles(dut.clk, 5)
                return True
        except AttributeError:
            break
    await ClockCycles(dut.clk, timeout_clk)
    return False


async def monitor_pred_events(dut, pred_emit_ns_by_ts48: dict[int, int]) -> None:
    previous = 0
    while True:
        await RisingEdge(dut.clk)
        current = int(dut.pred_valid.value)
        if current == 1 and previous == 0:
            pred_emit_ns_by_ts48[int(dut.pred_timestamp.value)] = int(
                get_sim_time(unit="ns")
            )
        previous = current


def write_metrics_csv(path: Path, samples: list[LiveSample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = [
        "prediction_index",
        "abs_idx",
        "timestamp",
        "latency_us",
        "emit_time_ns",
    ]
    for horizon in HORIZONS_MIN:
        headers.extend(
            [
                f"pred_t{horizon}m_kw",
                f"target_t{horizon}m_kw",
                f"py_t{horizon}m_int",
                f"rtl_t{horizon}m_int",
            ]
        )
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        for index, sample in enumerate(samples):
            row = [
                index,
                sample.abs_idx,
                sample.timestamp.isoformat(sep=" "),
                (
                    ""
                    if sample.pred_latency_ns is None
                    else sample.pred_latency_ns / 1000.0
                ),
                "" if sample.pred_emit_ns is None else sample.pred_emit_ns,
            ]
            pred_kw = sample.pred_kw
            for head in range(D_OUT):
                row.extend(
                    [
                        pred_kw[head],
                        sample.targets_kw[head],
                        sample.py_ints[head],
                        sample.pred_ints[head],
                    ]
                )
            writer.writerow(row)


if cocotb is not None:

    @cocotb.test()
    async def live_plot_spi_predictions(dut):
        config = LiveConfig.from_env()
        figure = LiveFigure(config)

        cocotb.start_soon(Clock(dut.clk, SYS_CLK_NS, unit="ns").start())
        cocotb.start_soon(monitor_pred_events(dut, pred_emit_ns_by_ts48 := {}))

        dut.rst_n.value = 0
        dut.spi_sclk.value = 0
        dut.spi_mosi.value = 0
        dut.spi_cs_n.value = 1
        await ClockCycles(dut.clk, 20)
        dut.rst_n.value = 1
        await ClockCycles(dut.clk, 20)

        max_horizon = max(HORIZONS_MIN)
        needed_rows = ROLLING_WIN + config.windows + max_horizon + 8
        power_kw, timestamps = load_csv_data(config.csv_path, max_rows=needed_rows)
        power_arr = np.array(power_kw, dtype=np.float64)
        first_send = ROLLING_WIN
        if len(power_arr) < needed_rows:
            raise AssertionError(
                f"Dataset too short for {config.windows} streamed samples: {len(power_arr)} rows"
            )

        z_int16 = []
        for abs_idx in range(first_send, len(power_arr)):
            hist = power_arr[abs_idx - ROLLING_WIN : abs_idx]
            mu = hist.mean()
            sig = hist.std() + 1e-6
            z_int16.append(clip_i16(((power_arr[abs_idx] - mu) / sig) * Q_TCN_SCALE))

        qnpz = np.load(INT16_WEIGHTS_NPZ)
        qweights = {key: qnpz[key] for key in qnpz.files}
        with INT16_META_JSON.open() as handle:
            scales = json.load(handle)

        ts48_to_abs_idx = {
            make_timestamp_48(timestamps[abs_idx]): abs_idx
            for abs_idx in range(first_send, first_send + config.windows)
        }
        push_done_ns_by_abs_idx: dict[int, int] = {}
        py_predictions: dict[int, list[int]] = {}
        samples: list[LiveSample] = []
        prediction_gaps_ns: list[int] = []
        rtl_py_abs_errs: list[float] = []

        ring64 = np.zeros(T_LEN, dtype=np.int64)
        ring_head = 0
        p_last_z = 0
        delta_last = 0
        delta_prev = 0
        delta_pp = 0
        pred_count = 0
        max_windows = max(config.windows - T_LEN, 0)
        last_emit_ns = None

        dut._log.info(
            f"Live monitor: csv={config.csv_path} windows={config.windows} max_predictions={max_windows} heads={config.heads}"
        )

        for rel_idx in range(T_LEN):
            abs_idx = first_send + rel_idx
            z_samp = z_int16[rel_idx]
            ring64[ring_head] = z_samp
            ring_head = (ring_head + 1) % T_LEN
            new_delta = z_samp - p_last_z
            delta_pp = delta_prev
            delta_prev = delta_last
            delta_last = new_delta
            p_last_z = z_samp
            await spi_transaction_168(
                dut, pack_word(make_timestamp_48(timestamps[abs_idx]), z_samp)
            )
            push_done_ns_by_abs_idx[abs_idx] = int(get_sim_time(unit="ns"))

        await wait_for_inference(dut)

        for rel_idx in range(T_LEN, min(len(z_int16), config.windows)):
            abs_idx = first_send + rel_idx
            abs_idx_pred = abs_idx - 1

            window = np.array(
                [ring64[(ring_head + index) % T_LEN] for index in range(T_LEN)],
                dtype=np.int64,
            )
            ts_pred = timestamps[abs_idx_pred]
            ts_tuple = (
                ts_pred.month,
                ts_pred.day,
                ts_pred.hour,
                ts_pred.minute,
                ts_pred.weekday(),
                ts_pred.isocalendar()[1],
            )
            aug_int = compute_aug_features(
                window, ts_tuple, p_last_z, delta_last, delta_pp
            )
            py_pred = integer_forward_from_int(qweights, scales, window, aug_int)
            py_predictions[abs_idx_pred] = [int(value) for value in py_pred.flatten()]

            z_samp = z_int16[rel_idx]
            miso = await spi_transaction_168(
                dut, pack_word(make_timestamp_48(timestamps[abs_idx]), z_samp)
            )
            push_done_ns_by_abs_idx[abs_idx] = int(get_sim_time(unit="ns"))

            ring64[ring_head] = z_samp
            ring_head = (ring_head + 1) % T_LEN
            new_delta = z_samp - p_last_z
            delta_pp = delta_prev
            delta_prev = delta_last
            delta_last = new_delta
            p_last_z = z_samp

            if ((miso >> 167) & 1) == 1:
                pred_112 = (miso >> 48) & ((1 << 112) - 1)
                pred_ts48 = unpack_timestamp(miso)
                pred_vals = unpack_pred(pred_112)
                pred_abs_idx = ts48_to_abs_idx.get(pred_ts48)
                if pred_abs_idx is not None and pred_abs_idx in py_predictions:
                    targets_kw = compute_targets(power_arr, pred_abs_idx)
                    if targets_kw is not None:
                        emit_ns = pred_emit_ns_by_ts48.get(pred_ts48)
                        latency_ns = None
                        push_done_ns = push_done_ns_by_abs_idx.get(pred_abs_idx)
                        if emit_ns is not None and push_done_ns is not None:
                            latency_ns = emit_ns - push_done_ns
                        if emit_ns is not None and last_emit_ns is not None:
                            prediction_gaps_ns.append(emit_ns - last_emit_ns)
                        if emit_ns is not None:
                            last_emit_ns = emit_ns

                        py_ints = py_predictions[pred_abs_idx]
                        rtl_py_abs_errs.extend(
                            abs(float(rtl) - float(py))
                            for rtl, py in zip(pred_vals, py_ints)
                        )
                        sample = LiveSample(
                            abs_idx=pred_abs_idx,
                            timestamp=timestamps[pred_abs_idx],
                            pred_ints=pred_vals,
                            py_ints=py_ints,
                            targets_kw=targets_kw,
                            pred_latency_ns=latency_ns,
                            pred_emit_ns=emit_ns,
                        )
                        samples.append(sample)
                        pred_count += 1

                        if (
                            pred_count % config.refresh_every == 0
                            or pred_count == 1
                            or pred_count == max_windows
                        ):
                            mae_values = [
                                abs(s.pred_kw[head] - s.targets_kw[head])
                                for s in samples
                                for head in range(D_OUT)
                            ]
                            overall_mae = (
                                float(np.mean(mae_values)) if mae_values else None
                            )
                            rtl_py_mean_abs = (
                                float(np.mean(rtl_py_abs_errs))
                                if rtl_py_abs_errs
                                else 0.0
                            )
                            mean_latency_us = (
                                float(
                                    np.mean(
                                        [
                                            s.pred_latency_ns / 1000.0
                                            for s in samples
                                            if s.pred_latency_ns is not None
                                        ]
                                    )
                                )
                                if any(s.pred_latency_ns is not None for s in samples)
                                else None
                            )
                            mean_gap_us = (
                                float(
                                    np.mean(
                                        [gap / 1000.0 for gap in prediction_gaps_ns]
                                    )
                                )
                                if prediction_gaps_ns
                                else None
                            )
                            figure.update(
                                samples,
                                overall_mae,
                                rtl_py_mean_abs,
                                mean_latency_us,
                                mean_gap_us,
                            )
                            dut._log.info(
                                f"pred={pred_count}/{max_windows} overall_mae_kw={(overall_mae if overall_mae is not None else float('nan')):.4f} avg_latency_us={(mean_latency_us if mean_latency_us is not None else float('nan')):.2f}"
                            )

            if pred_count >= max_windows:
                break

            await wait_for_inference(dut)

        mae_by_head = []
        for head in range(D_OUT):
            errors = [
                abs(sample.pred_kw[head] - sample.targets_kw[head])
                for sample in samples
            ]
            mae_by_head.append(float(np.mean(errors)) if errors else float("nan"))
        overall_mae = float(np.nanmean(mae_by_head)) if samples else float("nan")
        rtl_py_mean_abs = float(np.mean(rtl_py_abs_errs)) if rtl_py_abs_errs else 0.0
        latency_us_all = [
            sample.pred_latency_ns / 1000.0
            for sample in samples
            if sample.pred_latency_ns is not None
        ]
        mean_latency_us = float(np.mean(latency_us_all)) if latency_us_all else None
        mean_gap_us = (
            float(np.mean([gap / 1000.0 for gap in prediction_gaps_ns]))
            if prediction_gaps_ns
            else None
        )

        dut._log.info("=" * 72)
        dut._log.info(f"Collected {len(samples)} predictions")
        dut._log.info(f"Overall MAE (kW): {overall_mae:.4f}")
        dut._log.info(f"RTL vs Python mean abs error (INT16): {rtl_py_mean_abs:.2f}")
        if mean_latency_us is not None:
            dut._log.info(f"Average latency: {mean_latency_us:.2f} us")
        if mean_gap_us is not None:
            dut._log.info(f"Average emit gap: {mean_gap_us:.2f} us")
        for head, mae in enumerate(mae_by_head):
            dut._log.info(f"Head t+{HORIZONS_MIN[head]:>4}m MAE: {mae:.4f} kW")
        dut._log.info("=" * 72)

        if config.save_csv is not None:
            write_metrics_csv(config.save_csv, samples)
            dut._log.info(f"Wrote metrics CSV to {config.save_csv}")

        figure.update(
            samples, overall_mae, rtl_py_mean_abs, mean_latency_us, mean_gap_us
        )
        figure.finalize()
        if config.save_figure is not None:
            dut._log.info(f"Wrote figure to {config.save_figure}")

        assert samples, "No predictions captured"
        assert (
            rtl_py_mean_abs == 0.0
        ), "RTL predictions diverged from the Python INT16 golden"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Live RTL prediction plotter for system_top_spi"
    )
    parser.add_argument(
        "--windows",
        type=int,
        default=200,
        help="Streamed samples after the 1440-sample normalization warmup",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "data" / "household_clean.csv",
        help="CSV with Timestamp and Global_active_power columns",
    )
    parser.add_argument(
        "--heads",
        default="0,3,6",
        help="Comma-separated head indices to overlay in the live trace",
    )
    parser.add_argument(
        "--tail",
        type=int,
        default=120,
        help="Recent predictions to keep in the line plots",
    )
    parser.add_argument(
        "--refresh-every", type=int, default=4, help="Redraw cadence in predictions"
    )
    parser.add_argument(
        "--waves", action="store_true", help="Enable Verilator waveform dumping"
    )
    parser.add_argument(
        "--no-banked", action="store_true", help="Disable banked TCN weight memories"
    )
    parser.add_argument(
        "--no-plot", action="store_true", help="Disable the interactive plot window"
    )
    parser.add_argument(
        "--save-figure",
        type=Path,
        default=ROOT / "sim_build" / "rtl_live_plot.png",
        help="Final figure path; set to '' in the environment to disable when embedding",
    )
    parser.add_argument(
        "--save-csv",
        type=Path,
        default=ROOT / "sim_build" / "rtl_live_metrics.csv",
        help="Per-prediction metrics CSV output",
    )
    args = parser.parse_args()

    try:
        _parse_heads(args.heads)
    except ValueError as exc:
        parser.error(str(exc))

    try:
        from cocotb_tools.runner import get_runner
    except ImportError:
        sys.exit("ERROR: cocotb not installed. Run: pip install cocotb")

    runner = get_runner("verilator")
    _scrub_xilinx_runtime_env()

    os.environ["EDGEAI_LIVE_WINDOWS"] = str(args.windows)
    os.environ["EDGEAI_LIVE_CSV"] = str(args.dataset)
    os.environ["EDGEAI_LIVE_HEADS"] = args.heads
    os.environ["EDGEAI_LIVE_TAIL"] = str(args.tail)
    os.environ["EDGEAI_LIVE_REFRESH"] = str(args.refresh_every)
    os.environ["EDGEAI_LIVE_ENABLE_PLOT"] = "0" if args.no_plot else "1"
    os.environ["EDGEAI_LIVE_SAVE_FIGURE"] = (
        str(args.save_figure) if args.save_figure else ""
    )
    os.environ["EDGEAI_LIVE_SAVE_CSV"] = str(args.save_csv) if args.save_csv else ""
    os.environ["EDGEAI_LIVE_BANKED"] = "0" if args.no_banked else "1"
    os.environ["EDGEAI_LIVE_WAVES"] = "1" if args.waves else "0"

    hex_dir = str(SPI_EVAL_DIR) + "/"
    tcn_bank_hex_dir = (str(STREAM_EVAL_DIR) + "/") if not args.no_banked else ""

    runner.build(
        sources=gather_sv_files(),
        hdl_toplevel="system_top_spi",
        always=True,
        waves=args.waves,
        build_args=[
            "--timing",
            "-Wno-fatal",
            "-Wno-WIDTHTRUNC",
            "-Wno-WIDTHEXPAND",
            "-Wno-CASEINCOMPLETE",
            "-Wno-LATCH",
            "-Wno-UNOPTFLAT",
            *(["--trace-structs"] if args.waves else []),
            f'-GWEIGHT_HEX_DIR="{hex_dir}"',
            f'-GTCN_BANK_HEX_DIR="{tcn_bank_hex_dir}"',
        ],
        parameters={
            "D_OUT": D_OUT,
            "N_PAR": 8,
            "USE_INTERNAL_WEIGHT_MEM": 1,
            "USE_BANKED_TCN_WEIGHT_MEM": 0 if args.no_banked else 1,
        },
    )

    try:
        runner.test(
            hdl_toplevel="system_top_spi",
            test_module="tools.rtl_live_plot",
            waves=args.waves,
        )
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
        if code != 0 and _results_xml_passed(RESULTS_XML):
            print(
                "NOTE: cocotb test passed, but Verilator exited with a known post-$finish error; treating run as success."
            )
            return 0
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
