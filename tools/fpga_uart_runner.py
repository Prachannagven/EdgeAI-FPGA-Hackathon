#!/usr/bin/env python3
"""
FPGA UART runner for EdgeAI Zynq PS<->PL bridge.

Features:
- Connect to UART bridge (`uart_axi_bridge.c`) using pyserial.
- Run basic smoke tests (STATUS/CLEARBUF/PUSH/INFER64/READRES).
- Stream sliding windows from CSV dataset via INFER64.
- Parse FPGA outputs and report running latency/output stats.
- Optional target comparison against future values from the dataset.

Example:
  python tools/fpga_uart_runner.py \
    --port /dev/ttyUSB0 \
    --dataset data/household_clean.csv \
    --max-windows 200 \
    --input-column Global_active_power \
    --input-scale 1000
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

PROMPT = "> "
RESULT_RE = re.compile(r"y\[(\d+)\]=(-?\d+)")
ELAPSED_RE = re.compile(r"elapsed_ms=([0-9]+(?:\.[0-9]+)?)")
STATUS_RE = re.compile(
    r"STATUS\s+raw=0x([0-9A-Fa-f]+)\s+busy=(\d+)\s+done=(\d+)\s+fill=(\d+)"
)


@dataclass
class WindowResult:
    window_index: int
    start_row: int
    elapsed_ms: Optional[float]
    outputs: List[int]
    ok: bool
    message: str = ""


@dataclass
class RunningStats:
    latencies_ms: List[float] = field(default_factory=list)
    outputs_by_head: Dict[int, List[int]] = field(default_factory=dict)
    total_windows: int = 0
    ok_windows: int = 0
    failed_windows: int = 0
    timeout_windows: int = 0

    def add_result(self, res: WindowResult) -> None:
        self.total_windows += 1
        if res.ok:
            self.ok_windows += 1
            if res.elapsed_ms is not None:
                self.latencies_ms.append(res.elapsed_ms)
            for i, v in enumerate(res.outputs):
                self.outputs_by_head.setdefault(i, []).append(v)
        else:
            self.failed_windows += 1
            if "TIMEOUT" in res.message.upper():
                self.timeout_windows += 1


class UartBridgeClient:
    def __init__(
        self, port: str, baud: int, timeout_s: float, verbose: bool = False
    ) -> None:
        self.port = port
        self.baud = baud
        self.timeout_s = timeout_s
        self.verbose = verbose
        self.ser: Optional[Any] = None
        self.last_raw: str = ""

    def connect(self) -> None:
        try:
            import serial  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "pyserial is required. Install with: pip install pyserial"
            ) from exc

        self.ser = serial.Serial(self.port, self.baud, timeout=0.05)
        self._drain_boot(max_wait_s=self.timeout_s)
        self._resync_prompt(max_wait_s=min(2.0, self.timeout_s))

    def pulse_dtr(self, low_s: float = 0.15, high_s: float = 0.2) -> None:
        ser = self._require()
        try:
            ser.dtr = False
            time.sleep(max(0.0, low_s))
            ser.dtr = True
            time.sleep(max(0.0, high_s))
        except Exception:
            # Not all adapters expose DTR control.
            return

    def close(self) -> None:
        if self.ser is not None:
            self.ser.close()
            self.ser = None

    def _require(self) -> Any:
        if self.ser is None:
            raise RuntimeError("UART not connected")
        return self.ser

    def _drain_boot(self, max_wait_s: float) -> str:
        end = time.time() + max_wait_s
        buf = ""
        ser = self._require()
        while time.time() < end:
            n = ser.in_waiting
            chunk = ser.read(n if n > 0 else 1)
            if chunk:
                buf += chunk.decode(errors="replace")
                if PROMPT in buf:
                    break
            else:
                time.sleep(0.01)
        if self.verbose and buf.strip():
            print("[UART][BOOT]")
            print(buf.strip())
        return buf

    def _resync_prompt(self, max_wait_s: float) -> None:
        """Send a newline and try to get a clean prompt after connect/reset."""
        ser = self._require()
        end = time.time() + max_wait_s
        while time.time() < end:
            ser.write(b"\n")
            ser.flush()
            raw = self._read_until_prompt(0.4)
            if PROMPT in raw:
                if self.verbose:
                    print("[UART][SYNC] Prompt detected")
                return
            time.sleep(0.05)
        if self.verbose:
            print("[UART][SYNC] Prompt not detected during resync window")

    def run_command(self, cmd: str, wait_s: float = 3.0) -> List[str]:
        ser = self._require()
        payload = (cmd.strip() + "\n").encode("ascii", errors="ignore")
        ser.write(payload)
        ser.flush()
        raw = self._read_until_prompt(wait_s)
        self.last_raw = raw
        lines = _split_clean_lines(raw)
        if self.verbose:
            print(f"[UART][CMD] {cmd}")
            if raw:
                print(f"[UART][RAW] {repr(raw[:400])}")
            for ln in lines:
                print(f"[UART][RSP] {ln}")
        return lines

    def probe_console(
        self,
        probe_s: float,
        baud_candidates: Sequence[int],
    ) -> List[Tuple[int, str]]:
        """Actively probe the target console across candidate baud rates."""
        ser = self._require()
        reports: List[Tuple[int, str]] = []
        for baud in baud_candidates:
            try:
                ser.baudrate = int(baud)
            except Exception:
                reports.append((int(baud), "(failed to set baud)"))
                continue

            # Flush any stale data before probing a new baud.
            try:
                ser.reset_input_buffer()
            except Exception:
                pass

            ser.write(b"\r\nHELP\r\nSTATUS\r\n")
            ser.flush()

            raw = self._read_until_prompt(probe_s)
            self.last_raw = raw
            sample = raw.strip()
            if not sample:
                sample = "(no data)"
            if len(sample) > 400:
                sample = sample[:400] + " ..."
            reports.append((int(baud), sample))

        return reports

    def _read_until_prompt(self, max_wait_s: float) -> str:
        ser = self._require()
        end = time.time() + max_wait_s
        buf = ""
        while time.time() < end:
            n = ser.in_waiting
            chunk = ser.read(n if n > 0 else 1)
            if chunk:
                buf += chunk.decode(errors="replace")
                if PROMPT in buf:
                    break
            else:
                time.sleep(0.005)
        return buf


def _split_clean_lines(text: str) -> List[str]:
    text = text.replace("\r", "\n")
    lines: List[str] = []
    for line in text.split("\n"):
        s = line.strip()
        if not s or s == ">":
            continue
        if s.endswith(">") and len(s) == 1:
            continue
        if s == PROMPT.strip():
            continue
        lines.append(s)
    return lines


def _clip_i16(v: int) -> int:
    return max(-32768, min(32767, v))


def quantize_to_i16(x: float, scale: float, offset: float = 0.0) -> int:
    q = int(round(x * scale + offset))
    return _clip_i16(q)


def parse_results(lines: Sequence[str]) -> List[int]:
    merged = " ".join(lines)
    found: Dict[int, int] = {}
    for m in RESULT_RE.finditer(merged):
        found[int(m.group(1))] = int(m.group(2))
    if not found:
        return []
    return [found[i] for i in sorted(found)]


def parse_elapsed_ms(lines: Sequence[str]) -> Optional[float]:
    for ln in lines:
        m = ELAPSED_RE.search(ln)
        if m:
            return float(m.group(1))
    return None


def parse_status(lines: Sequence[str]) -> Optional[Tuple[int, int, int, int]]:
    for ln in lines:
        m = STATUS_RE.search(ln)
        if m:
            return (
                int(m.group(1), 16),
                int(m.group(2)),
                int(m.group(3)),
                int(m.group(4)),
            )
    return None


def format_float(v: float) -> str:
    if math.isnan(v):
        return "nan"
    return f"{v:.4f}"


def summary_percentiles(values: Sequence[float]) -> Dict[str, float]:
    if not values:
        return {
            "min": math.nan,
            "p50": math.nan,
            "p95": math.nan,
            "max": math.nan,
            "mean": math.nan,
        }
    arr = sorted(values)

    def pct(p: float) -> float:
        if len(arr) == 1:
            return arr[0]
        idx = (len(arr) - 1) * p
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        if lo == hi:
            return arr[lo]
        frac = idx - lo
        return arr[lo] * (1.0 - frac) + arr[hi] * frac

    return {
        "min": arr[0],
        "p50": pct(0.50),
        "p95": pct(0.95),
        "max": arr[-1],
        "mean": statistics.fmean(arr),
    }


def read_csv_column(dataset: Path, column: str) -> List[float]:
    vals: List[float] = []
    with dataset.open("r", newline="") as f:
        reader = csv.DictReader(f)
        if column not in (reader.fieldnames or []):
            raise ValueError(f"Column '{column}' not found in {dataset}")
        for row in reader:
            raw = row.get(column, "")
            if raw is None or raw == "":
                continue
            vals.append(float(raw))
    if not vals:
        raise ValueError(f"No numeric rows read from column '{column}'")
    return vals


def build_windows(
    values: Sequence[float], window_len: int, stride: int, max_windows: int
) -> Iterable[Tuple[int, List[float]]]:
    count = 0
    start = 0
    n = len(values)
    while start + window_len <= n:
        yield start, list(values[start : start + window_len])
        count += 1
        if max_windows > 0 and count >= max_windows:
            break
        start += stride


def run_smoke_tests(client: UartBridgeClient) -> bool:
    print("[SMOKE] Running STATUS")
    st_lines = client.run_command("STATUS", wait_s=2.0)
    st = parse_status(st_lines)
    if st is None:
        print("[SMOKE][FAIL] STATUS parse failed")
        if st_lines:
            print("[SMOKE][UART] STATUS response lines:")
            for ln in st_lines:
                print(f"[SMOKE][UART] {ln}")
        else:
            print("[SMOKE][UART] No response lines received")
        if client.last_raw:
            raw = client.last_raw
            if len(raw) > 400:
                raw = raw[:400] + " ..."
            print(f"[SMOKE][UART] Raw capture: {repr(raw)}")
        print(
            "[SMOKE][HINT] Verify serial port is the PS UART console (not JTAG control channel)"
        )
        return False
    print(f"[SMOKE] STATUS raw=0x{st[0]:08X} busy={st[1]} done={st[2]} fill={st[3]}")

    print("[SMOKE] Running CLEARBUF")
    clr_lines = client.run_command("CLEARBUF", wait_s=2.0)
    if not any("OK CLEARBUF" in ln for ln in clr_lines):
        print("[SMOKE][FAIL] CLEARBUF did not return OK")
        return False

    print("[SMOKE] Running PUSH 123")
    push_lines = client.run_command("PUSH 123", wait_s=2.0)
    if not any("OK PUSH" in ln for ln in push_lines):
        print("[SMOKE][FAIL] PUSH did not return OK")
        return False

    samples = [str(i) for i in range(64)]
    cmd = "INFER64 " + " ".join(samples)
    print("[SMOKE] Running INFER64 with ramp input")
    infer_lines = client.run_command(cmd, wait_s=8.0)
    if any("ERR" in ln for ln in infer_lines):
        print("[SMOKE][FAIL] INFER64 returned error")
        for ln in infer_lines:
            print(f"[SMOKE][UART] {ln}")
        return False

    elapsed = parse_elapsed_ms(infer_lines)
    results = parse_results(infer_lines)
    print(
        f"[SMOKE] elapsed_ms={elapsed if elapsed is not None else 'n/a'} outputs={results}"
    )

    res_lines = client.run_command("READRES", wait_s=2.0)
    res = parse_results(res_lines)
    if res:
        print(f"[SMOKE] READRES outputs={res}")

    print("[SMOKE] PASS")
    return True


def compare_outputs(
    results: List[WindowResult],
    target_values: Sequence[float],
    horizons: Sequence[int],
    output_scale: float,
) -> Dict[int, Dict[str, float]]:
    per_head_abs: Dict[int, List[float]] = {i: [] for i in range(len(horizons))}
    per_head_sq: Dict[int, List[float]] = {i: [] for i in range(len(horizons))}
    per_head_pct: Dict[int, List[float]] = {i: [] for i in range(len(horizons))}

    for r in results:
        if not r.ok:
            continue
        for head_idx, horizon in enumerate(horizons):
            if head_idx >= len(r.outputs):
                continue
            tgt_idx = r.start_row + horizon
            if tgt_idx >= len(target_values):
                continue
            pred = r.outputs[head_idx] / output_scale
            tgt = target_values[tgt_idx]
            err = pred - tgt
            per_head_abs[head_idx].append(abs(err))
            per_head_sq[head_idx].append(err * err)
            if abs(tgt) > 1e-9:
                per_head_pct[head_idx].append(abs(err) / abs(tgt) * 100.0)

    summary: Dict[int, Dict[str, float]] = {}
    for i in range(len(horizons)):
        abs_e = per_head_abs[i]
        sq_e = per_head_sq[i]
        pct_e = per_head_pct[i]
        if not abs_e:
            summary[i] = {
                "count": 0.0,
                "mae": math.nan,
                "rmse": math.nan,
                "mape": math.nan,
            }
            continue
        summary[i] = {
            "count": float(len(abs_e)),
            "mae": statistics.fmean(abs_e),
            "rmse": math.sqrt(statistics.fmean(sq_e)),
            "mape": statistics.fmean(pct_e) if pct_e else math.nan,
        }
    return summary


def run_dataset(
    client: UartBridgeClient,
    dataset: Path,
    input_column: str,
    input_scale: float,
    input_offset: float,
    window_len: int,
    stride: int,
    max_windows: int,
    infer_timeout_s: float,
    progress_every: int,
) -> Tuple[List[WindowResult], RunningStats]:
    values = read_csv_column(dataset, input_column)
    windows = build_windows(
        values, window_len=window_len, stride=stride, max_windows=max_windows
    )
    stats = RunningStats()
    out: List[WindowResult] = []

    for widx, (start_row, win) in enumerate(windows):
        samples_i16 = [
            quantize_to_i16(v, scale=input_scale, offset=input_offset) for v in win
        ]
        cmd = "INFER64 " + " ".join(str(v) for v in samples_i16)
        lines = client.run_command(cmd, wait_s=infer_timeout_s)

        err_lines = [ln for ln in lines if ln.startswith("ERR")]
        elapsed = parse_elapsed_ms(lines)
        outputs = parse_results(lines)

        if err_lines:
            msg = "; ".join(err_lines)
            res = WindowResult(widx, start_row, elapsed, outputs, ok=False, message=msg)
        else:
            ok = bool(outputs)
            msg = "" if ok else "No parsed outputs"
            res = WindowResult(widx, start_row, elapsed, outputs, ok=ok, message=msg)

        out.append(res)
        stats.add_result(res)

        if progress_every > 0 and ((widx + 1) % progress_every == 0):
            last = (
                f"lat={format_float(elapsed)}ms" if elapsed is not None else "lat=n/a"
            )
            state = "OK" if res.ok else f"FAIL ({res.message})"
            print(f"[RUN] window={widx+1} start_row={start_row} {last} {state}")

    return out, stats


def print_run_summary(stats: RunningStats) -> None:
    print("\n=== RUN SUMMARY ===")
    print(f"total_windows: {stats.total_windows}")
    print(f"ok_windows:    {stats.ok_windows}")
    print(f"failed:        {stats.failed_windows}")
    print(f"timeouts:      {stats.timeout_windows}")

    lat = summary_percentiles(stats.latencies_ms)
    print(
        "latency_ms: min={min} p50={p50} p95={p95} max={max} mean={mean}".format(
            min=format_float(lat["min"]),
            p50=format_float(lat["p50"]),
            p95=format_float(lat["p95"]),
            max=format_float(lat["max"]),
            mean=format_float(lat["mean"]),
        )
    )

    if not stats.outputs_by_head:
        print("outputs: no successful output samples")
        return

    print("outputs_per_head:")
    for head in sorted(stats.outputs_by_head):
        vals = stats.outputs_by_head[head]
        mn = min(vals)
        mx = max(vals)
        mean = statistics.fmean(vals)
        std = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        print(
            f"  head[{head}] count={len(vals)} min={mn} max={mx} mean={mean:.3f} std={std:.3f}"
        )


def print_comparison_summary(
    metrics: Dict[int, Dict[str, float]], horizons: Sequence[int]
) -> None:
    print("\n=== COMPARISON SUMMARY ===")
    print("(pred = output_int / output_scale, target = dataset future value)")
    for i, h in enumerate(horizons):
        m = metrics.get(i, {})
        cnt = int(m.get("count", 0.0))
        mae = m.get("mae", math.nan)
        rmse = m.get("rmse", math.nan)
        mape = m.get("mape", math.nan)
        print(
            f"head[{i}] horizon={h}m count={cnt} "
            f"MAE={format_float(mae)} RMSE={format_float(rmse)} MAPE%={format_float(mape)}"
        )


def parse_horizons(text: str) -> List[int]:
    out: List[int] = []
    for tok in text.split(","):
        tok = tok.strip()
        if not tok:
            continue
        out.append(int(tok))
    if not out:
        raise ValueError("At least one horizon is required")
    return out


def parse_baud_list(text: str) -> List[int]:
    out: List[int] = []
    for tok in text.split(","):
        tok = tok.strip()
        if not tok:
            continue
        out.append(int(tok))
    if not out:
        raise ValueError("At least one baud rate is required")
    return out


def print_port_info(port: str) -> None:
    try:
        from serial.tools import list_ports  # type: ignore
    except Exception:
        print("[INFO] pyserial list_ports unavailable")
        return

    found = False
    for p in list_ports.comports():
        if p.device != port:
            continue
        found = True
        print(f"[PORT] device={p.device}")
        print(f"[PORT] description={p.description}")
        print(f"[PORT] hwid={p.hwid}")
        if p.vid is not None and p.pid is not None:
            print(f"[PORT] vid=0x{p.vid:04x} pid=0x{p.pid:04x}")
        if p.serial_number:
            print(f"[PORT] serial={p.serial_number}")
        if p.manufacturer:
            print(f"[PORT] manufacturer={p.manufacturer}")
        if p.product:
            print(f"[PORT] product={p.product}")
    if not found:
        print(f"[PORT] No list_ports entry for {port}")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="UART smoke/data runner for EdgeAI FPGA app"
    )
    p.add_argument("--port", required=True, help="Serial port, e.g. /dev/ttyUSB0")
    p.add_argument("--baud", type=int, default=115200, help="UART baud rate")
    p.add_argument(
        "--connect-timeout",
        type=float,
        default=8.0,
        help="Seconds to wait for boot banner/prompt",
    )
    p.add_argument("--verbose-uart", action="store_true", help="Print all UART lines")
    p.add_argument(
        "--print-port-info",
        action="store_true",
        help="Print serial device metadata from pyserial list_ports",
    )
    p.add_argument(
        "--pulse-dtr",
        action="store_true",
        help="Pulse DTR once after connect before sending commands",
    )
    p.add_argument(
        "--debug-probe",
        action="store_true",
        help="Probe HELP/STATUS across baud candidates and print raw UART captures",
    )
    p.add_argument(
        "--probe-seconds",
        type=float,
        default=1.2,
        help="Per-baud probe duration in seconds",
    )
    p.add_argument(
        "--probe-bauds",
        default="115200,57600,38400,19200,9600",
        help="Comma-separated baud list used with --debug-probe",
    )

    p.add_argument(
        "--smoke-only", action="store_true", help="Run smoke tests only and exit"
    )
    p.add_argument(
        "--skip-smoke", action="store_true", help="Skip smoke tests before dataset run"
    )

    p.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/household_clean.csv"),
        help="CSV dataset path",
    )
    p.add_argument(
        "--input-column",
        default="Global_active_power",
        help="CSV column used as sequence input",
    )
    p.add_argument(
        "--target-column",
        default="Global_active_power",
        help="CSV column used for comparison target",
    )

    p.add_argument(
        "--input-scale",
        type=float,
        default=1000.0,
        help="Input float->int16 quant scale",
    )
    p.add_argument(
        "--input-offset",
        type=float,
        default=0.0,
        help="Input float->int16 quant offset",
    )
    p.add_argument(
        "--output-scale",
        type=float,
        default=1000.0,
        help="Output int->float scale divisor for comparison",
    )

    p.add_argument(
        "--window-len",
        type=int,
        default=64,
        help="Window length (must match INFER64 contract)",
    )
    p.add_argument("--stride", type=int, default=1, help="Sliding window stride")
    p.add_argument(
        "--max-windows",
        type=int,
        default=200,
        help="Max windows to send (<=0 means all)",
    )
    p.add_argument(
        "--infer-timeout",
        type=float,
        default=8.0,
        help="Seconds to wait for INFER64 response",
    )
    p.add_argument(
        "--progress-every", type=int, default=10, help="Print progress every N windows"
    )

    p.add_argument(
        "--compare",
        action="store_true",
        help="Enable target comparison using future dataset rows",
    )
    p.add_argument(
        "--horizons",
        default="5,30,60,360,720,1440",
        help="Comma-separated minute horizons mapped to output heads [0..N-1]",
    )

    return p


def main() -> int:
    args = build_arg_parser().parse_args()

    if args.window_len != 64:
        print(
            "ERROR: Current firmware command is INFER64, so --window-len must be 64",
            file=sys.stderr,
        )
        return 2

    client = UartBridgeClient(
        port=args.port,
        baud=args.baud,
        timeout_s=args.connect_timeout,
        verbose=args.verbose_uart,
    )

    try:
        print(f"[INFO] Connecting to UART {args.port} @ {args.baud}...")
        client.connect()
        print("[INFO] Connected")

        if args.print_port_info:
            print_port_info(args.port)

        if args.pulse_dtr:
            print("[INFO] Pulsing DTR")
            client.pulse_dtr()
            client._drain_boot(max_wait_s=1.0)
            client._resync_prompt(max_wait_s=1.0)

        if args.debug_probe:
            bauds = parse_baud_list(args.probe_bauds)
            print(
                f"[INFO] Probing console with HELP/STATUS at bauds={bauds} probe_s={args.probe_seconds}"
            )
            reports = client.probe_console(
                probe_s=args.probe_seconds,
                baud_candidates=bauds,
            )
            for baud, sample in reports:
                print(f"[PROBE] baud={baud} sample={repr(sample)}")

        if not args.skip_smoke:
            if not run_smoke_tests(client):
                print("[INFO] Smoke test failed")
                return 3
            if args.smoke_only:
                print("[INFO] Smoke-only mode complete")
                return 0
        elif args.smoke_only:
            print(
                "ERROR: --smoke-only and --skip-smoke cannot be used together",
                file=sys.stderr,
            )
            return 2

        print("[INFO] Starting dataset-driven INFER64 run")
        print(f"[INFO] dataset={args.dataset}")
        print(
            f"[INFO] input_column={args.input_column} input_scale={args.input_scale} input_offset={args.input_offset}"
        )

        results, stats = run_dataset(
            client=client,
            dataset=args.dataset,
            input_column=args.input_column,
            input_scale=args.input_scale,
            input_offset=args.input_offset,
            window_len=args.window_len,
            stride=args.stride,
            max_windows=args.max_windows,
            infer_timeout_s=args.infer_timeout,
            progress_every=args.progress_every,
        )

        print_run_summary(stats)

        if args.compare:
            horizons = parse_horizons(args.horizons)
            target_values = read_csv_column(args.dataset, args.target_column)
            metrics = compare_outputs(
                results=results,
                target_values=target_values,
                horizons=horizons,
                output_scale=args.output_scale,
            )
            print_comparison_summary(metrics, horizons)

        return 0

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user")
        return 130
    except Exception as exc:  # pragma: no cover
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
