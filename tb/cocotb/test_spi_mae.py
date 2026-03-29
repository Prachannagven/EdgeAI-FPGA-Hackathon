"""
Cocotb testbench: drive system_top_spi over SPI with real CSV data,
capture predictions, and report MAE against actual future values.

Input preprocessing:
  - Maintain a 1440-sample rolling window of raw kW values from the CSV.
  - At each step compute mu/sig from those 1440 prior samples and z-score.
  - Quantise to Q11 INT16: int16 = round(z * 2^11 = 2048).
  (The RTL's aug_feature_compute computes the 64-sample window stats
   (mean, var, std, min, max, autocorrelations) from the already-z-scored
   samples automatically.  The 1440-sample rolling normalisation must be
   done externally, exactly as in GPUDataStore during training.)

Output dequantisation:
  - fnn.2.a_frac_bits = 12  ->  pred_kW = output_int / 4096.0
  - Targets are raw kW from CSV, so MAE is directly in kW.

Usage (via run_cocotb.py):
    STREAM_SAMPLES=200 python tb/cocotb/run_cocotb.py
"""

from __future__ import annotations

import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, RisingEdge, Timer

import numpy as np

# ─── Project paths ────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from tb.golden.artifact_paths import (
    INT16_META_JSON,
    INT16_WEIGHTS_NPZ,
    QUANT_RESULTS_JSON,
)
from tb.golden.gen_stream_eval_vectors import (
    compute_aug_features,
    integer_forward_from_int,
)

# ─── Constants ────────────────────────────────────────────────────────────
CSV_PATH = ROOT / "data" / "household_clean.csv"
WEIGHTS_NPZ = INT16_WEIGHTS_NPZ
META_JSON = INT16_META_JSON
QUANT_RESULTS = QUANT_RESULTS_JSON

# Model was trained on z-scored input (1440-sample rolling window).
# Q-format: INT16 = round(z_score * 2^11)  (input_tcn.a_frac_bits = 11)
ROLLING_WIN = 1440
Q_TCN_SCALE = 1 << 11  # 2048 = 2^11

# Output: fnn.2.a_frac_bits = 12  ->  pred_kW = output_int / 4096.0
Q_OUT_SCALE = float(1 << 12)  # 4096.0

HORIZONS_MIN = [1, 10, 30, 60, 360, 720, 1440]
D_OUT = 7
T_LEN = 64

SYS_CLK_NS = 10  # 100 MHz
SPI_HALF_NS = 250  # ~2 MHz SPI

STREAM_SAMPLES = int(os.environ.get("STREAM_SAMPLES", "70"))
MAX_WINDOWS = max(STREAM_SAMPLES - T_LEN, 0)


# ─── Helpers ──────────────────────────────────────────────────────────────
def clip_i16(v: float) -> int:
    return max(-32768, min(32767, int(round(v))))


def pack_word(timestamp_48: int, sample_i16: int) -> int:
    """Pack 64-bit SPI word: {ts[47:0], sample[15:0]}."""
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
    """Unpack 112-bit prediction word into 7 signed INT16 values (MSB first)."""
    out = []
    for i in range(D_OUT):
        val = (pred_112 >> (16 * (D_OUT - 1 - i))) & 0xFFFF
        if val >= 0x8000:
            val -= 0x10000
        out.append(val)
    return out


def unpack_timestamp(miso_168: int) -> int:
    """Extract the 48-bit prediction timestamp from a 168-bit MISO frame."""
    return miso_168 & 0xFFFF_FFFF_FFFF


# ─── SPI driver coroutines ───────────────────────────────────────────────
async def spi_transaction_168(dut, word_64: int) -> int:
    """168-bit SPI transaction (SPI Mode 0, MSB first).

    spi_slave uses a left-shift register that holds the LAST 64 bits of MOSI
    in rx_shift at CS_n rise.  So the input word must occupy the last 64 bits:
      MOSI[0..103]   = 0  (filler)
      MOSI[104..167] = word_64  MSB-first

    MISO: TX shift-register loaded at CS_n fall → captures the prediction
    that was latched *before* this push (from the previous inference).

    Returns: full 168-bit MISO frame.
    """
    dut.spi_cs_n.value = 0
    await Timer(SPI_HALF_NS, units="ns")  # let CDC synchroniser detect cs_fall

    frame = 0
    for i in range(168):
        # data in bits [104..167]:  i=104 → word_64[63] (MSB), i=167 → word_64[0]
        bit = (word_64 >> (167 - i)) & 1 if i >= 104 else 0
        dut.spi_mosi.value = bit
        dut.spi_sclk.value = 1
        await Timer(SPI_HALF_NS, units="ns")
        frame = (frame << 1) | int(dut.spi_miso.value)  # sample MISO at SCLK rise
        dut.spi_sclk.value = 0
        await Timer(SPI_HALF_NS, units="ns")

    dut.spi_cs_n.value = 1
    dut.spi_mosi.value = 0
    await Timer(2 * SPI_HALF_NS, units="ns")
    return frame


async def wait_for_inference(dut, timeout_clk: int = 1_000_000) -> bool:
    """Poll the internal y_valid signal; fall back to a fixed wait.
    Returns True if y_valid was observed, False on timeout/inaccessible path.
    After detecting y_valid, waits an extra 5 cycles for start/pred_latch to
    propagate through the spi_slave FFs before CS_n is asserted.
    """
    for _ in range(timeout_clk):
        await RisingEdge(dut.clk)
        try:
            if dut.u_inference.u_system_top_stream.u_inf.y_valid.value == 1:
                await ClockCycles(dut.clk, 5)  # let start → pred_latch settle
                return True
        except AttributeError:
            break  # hierarchy not visible — use fixed timeout below
    await ClockCycles(dut.clk, timeout_clk)  # fallback = full timeout
    return False


# ─── CSV loader ───────────────────────────────────────────────────────────
def load_csv_data(max_rows: int = 0):
    power, timestamps = [], []
    with open(CSV_PATH) as f:
        for i, row in enumerate(csv.DictReader(f)):
            if max_rows and i >= max_rows:
                break
            power.append(float(row["Global_active_power"]))
            timestamps.append(datetime.strptime(row["Timestamp"], "%Y-%m-%d %H:%M:%S"))
    return power, timestamps


# ─── Main test ────────────────────────────────────────────────────────────
@cocotb.test()
async def test_spi_csv_mae(dut):
    """
    Drive z-scored CSV data through SPI, capture predictions, report kW MAE.

    For each CSV row abs_idx >= ROLLING_WIN:
      mu, sig = mean/std of power_kw[abs_idx-1440 : abs_idx]   (raw kW)
      z_int   = clip_i16(round((power_kw[abs_idx] - mu) / sig * 2048))

    The RTL's aug_feature_compute then computes the 64-sample window stats
    (mean, var, std, min, max, autocorrelations) from these z-scored integers
    automatically — we only need to supply the z-scored samples and timestamps.
    """

    cocotb.start_soon(Clock(dut.clk, SYS_CLK_NS, units="ns").start())

    dut.rst_n.value = 0
    dut.spi_sclk.value = 0
    dut.spi_mosi.value = 0
    dut.spi_cs_n.value = 1
    await ClockCycles(dut.clk, 20)
    dut.rst_n.value = 1
    await ClockCycles(dut.clk, 20)

    # ── Load CSV ────────────────────────────────────────────────────
    max_horizon = max(HORIZONS_MIN)
    needed = ROLLING_WIN + STREAM_SAMPLES + max_horizon + 8
    power_kw, timestamps = load_csv_data(max_rows=needed)
    power_arr = np.array(power_kw, dtype=np.float64)
    n_rows = len(power_arr)
    dut._log.info(
        f"Loaded {n_rows} rows for {STREAM_SAMPLES} streamed samples "
        f"({MAX_WINDOWS} inferences after warmup)"
    )

    # ── Pre-compute per-sample rolling z-score to Q11 INT16 ─────────
    first_send = ROLLING_WIN
    z_int16: list[int] = []
    for abs_idx in range(first_send, n_rows):
        hist = power_arr[abs_idx - ROLLING_WIN : abs_idx]
        mu = hist.mean()
        sig = hist.std() + 1e-6
        z = (power_arr[abs_idx] - mu) / sig
        z_int16.append(clip_i16(z * Q_TCN_SCALE))

    dut._log.info(f"Prepared {len(z_int16)} streamed input samples")

    # ── Load weights for Python golden ───────────────────────────────
    qnpz = np.load(WEIGHTS_NPZ)
    qweights = {k: qnpz[k] for k in qnpz.files}
    with open(META_JSON) as f:
        scales = json.load(f)

    # ── State tracking ───────────────────────────────────────────────
    # Each SPI transaction is 168 bits (push sample in MOSI[63:0], read
    # prediction from MISO simultaneously — no separate read transaction).
    # spi_slave clears has_pred on CS_n rise, so the prediction in MISO
    # during push N is for the inference triggered by push N-1.
    ring64 = np.zeros(T_LEN, dtype=np.int64)
    ring_head = 0
    p_last_z = 0
    delta_last = 0
    delta_prev = 0
    delta_pp = 0

    ts48_to_abs_idx = {
        make_timestamp_48(timestamps[abs_idx]): abs_idx
        for abs_idx in range(first_send, min(n_rows, first_send + STREAM_SAMPLES))
    }
    py_predictions: dict[int, list[int]] = {}
    predictions_rtl: list[tuple[int, list[int]]] = []
    predictions_py: list[tuple[int, list[int]]] = []
    n_pushed = 0
    pred_count = 0

    # ── Phase 1: fill ring buffer (first T_LEN samples) ─────────────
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
        word = pack_word(make_timestamp_48(timestamps[abs_idx]), z_samp)
        await spi_transaction_168(dut, word)  # MISO has_pred=0 during fill
        n_pushed += 1

    dut._log.info(f"Warmup complete: {n_pushed}/{STREAM_SAMPLES} samples pushed")
    await wait_for_inference(dut)
    dut._log.info("Starting inference capture")

    # ── Phase 2: sliding predictions ─────────────────────────────────
    # Push sample N+1 → MISO captures prediction for window ending at N.
    # Python golden is computed from ring state *before* that push.
    for rel_idx in range(T_LEN, min(len(z_int16), STREAM_SAMPLES)):
        abs_idx = first_send + rel_idx
        abs_idx_pred = abs_idx - 1  # last sample of the window just inferred

        # ── Python golden (ring state = window ending at abs_idx_pred) ─
        window = np.array(
            [ring64[(ring_head + j) % T_LEN] for j in range(T_LEN)],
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
        aug_int = compute_aug_features(window, ts_tuple, p_last_z, delta_last, delta_pp)
        py_pred = integer_forward_from_int(qweights, scales, window, aug_int)
        py_predictions[abs_idx_pred] = [int(v) for v in py_pred.flatten()]

        # ── Push sample + capture MISO (prediction for abs_idx_pred) ──
        z_samp = z_int16[rel_idx]
        word = pack_word(make_timestamp_48(timestamps[abs_idx]), z_samp)
        miso = await spi_transaction_168(dut, word)

        # ── Update Python-side ring + delta after push ─────────────────
        ring64[ring_head] = z_samp
        ring_head = (ring_head + 1) % T_LEN
        new_delta = z_samp - p_last_z
        delta_pp = delta_prev
        delta_prev = delta_last
        delta_last = new_delta
        p_last_z = z_samp
        n_pushed += 1

        # ── Extract prediction from MISO ───────────────────────────────
        has_pred_flag = (miso >> 167) & 1
        if has_pred_flag:
            pred_112 = (miso >> 48) & ((1 << 112) - 1)
            pred_ts48 = unpack_timestamp(miso)
            pred_vals = unpack_pred(pred_112)
            pred_abs_idx = ts48_to_abs_idx.get(pred_ts48)
            if pred_abs_idx is None:
                dut._log.warning(
                    f"Skipping prediction with unknown timestamp 0x{pred_ts48:012x}"
                )
            elif pred_abs_idx not in py_predictions:
                dut._log.warning(
                    f"Skipping prediction for abs_idx={pred_abs_idx} because Python golden is not available yet"
                )
            else:
                predictions_rtl.append((pred_abs_idx, pred_vals))
                predictions_py.append((pred_abs_idx, py_predictions[pred_abs_idx]))
                pred_count += 1
                dut._log.info(
                    f"Progress: {pred_count}/{MAX_WINDOWS} inferences captured"
                )
        else:
            dut._log.info(
                f"Progress: waiting for prediction after push {n_pushed}/{STREAM_SAMPLES}"
            )

        if pred_count >= MAX_WINDOWS:
            break

        # ── Wait for next inference (triggered by push just sent) ──────
        await wait_for_inference(dut)

    # ════════════════════════════════════════════════════════════════════
    # Results
    # ════════════════════════════════════════════════════════════════════
    dut._log.info(f"\n{'='*70}")
    dut._log.info(f"Collected {pred_count} predictions from {n_pushed} pushed samples")
    dut._log.info(f"{'='*70}")

    # ── 1. RTL vs Python golden (should be 0 — bit-exact match) ─────
    rtl_py_errs: list[list[float]] = [[] for _ in range(D_OUT)]
    for (ai_r, r_pred), (ai_p, p_pred) in zip(predictions_rtl, predictions_py):
        assert ai_r == ai_p, "Window index mismatch between RTL and Py golden"
        for h in range(D_OUT):
            rtl_py_errs[h].append(abs(r_pred[h] - p_pred[h]))

    if rtl_py_errs[0]:
        n = len(rtl_py_errs[0])
        dut._log.info("\n── RTL vs Python Golden (INT16 units, should be 0) ──")
        for h in range(D_OUT):
            mae = sum(rtl_py_errs[h]) / n
            dut._log.info(f"  Head {h} ({HORIZONS_MIN[h]:>5d} min): {mae:.1f}")
        rtl_py_mean = sum(sum(v) for v in rtl_py_errs) / (n * D_OUT)
        dut._log.info(f"  Mean: {rtl_py_mean:.1f}")
        assert (
            rtl_py_mean == 0.0
        ), "RTL predictions diverged from the Python INT16 golden"

    # ── 2. RTL MAE vs actual future mean power (kW) ─────────────────
    # pred_kW = output_int / 4096  (fnn.2.a_frac_bits = 12)
    # target   = mean raw kW over the corresponding future horizon,
    #            matching the training targets in GPUDataStore.
    per_head: list[list[float]] = [[] for _ in range(D_OUT)]
    for abs_idx, pred_vals in predictions_rtl:
        future = power_arr[abs_idx + 1 : abs_idx + max_horizon + 1]
        if len(future) < max_horizon:
            continue

        targets = [
            future[0],
            float(future[:10].mean()),
            float(future[:30].mean()),
            float(future[:60].mean()),
            float(future[:360].mean()),
            float(future[:720].mean()),
            float(future[:1440].mean()),
        ]
        for h_idx, horizon in enumerate(HORIZONS_MIN):
            pred_kw = pred_vals[h_idx] / Q_OUT_SCALE
            per_head[h_idx].append(abs(pred_kw - targets[h_idx]))

    dut._log.info("\n── RTL MAE vs Actual Future Mean (kW) ──")
    dut._log.info(f"  {'Horizon':>10s}  {'N':>4s}  {'MAE (kW)':>10s}")
    dut._log.info(f"  {'-'*10}  {'-'*4}  {'-'*10}")
    all_maes = []
    for h_idx, horizon in enumerate(HORIZONS_MIN):
        if per_head[h_idx]:
            mae = sum(per_head[h_idx]) / len(per_head[h_idx])
            all_maes.append(mae)
            dut._log.info(
                f"  t+{horizon:>5d} min  {len(per_head[h_idx]):>4d}  {mae:>10.4f}"
            )
        else:
            dut._log.info(f"  t+{horizon:>5d} min     0       N/A")

    if all_maes:
        dut._log.info(f"\n  Overall Mean MAE (kW) = {sum(all_maes)/len(all_maes):.4f}")

    # ── 3. Reference MAE from offline quantization eval ─────────────
    if QUANT_RESULTS.exists():
        with open(QUANT_RESULTS) as f:
            qr = json.load(f)
        ref = qr.get("INT16", {})
        ref_mean = ref.get("mae_mean")
        ref_per = ref.get("mae_per_target", [])
        if ref_mean is not None:
            dut._log.info(
                "\n── Reference INT16 MAE (offline z-scored calibration set) ──"
            )
            dut._log.info(f"  Mean MAE = {ref_mean:.4f} kW")
            for h_idx, horizon in enumerate(HORIZONS_MIN):
                if h_idx < len(ref_per):
                    dut._log.info(f"  t+{horizon:>5d} min: {ref_per[h_idx]:.4f} kW")

    dut._log.info(f"\n{'='*70}")
    dut._log.info("DONE")
