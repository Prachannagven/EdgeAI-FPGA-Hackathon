#!/usr/bin/env python3
"""
Verilator + cocotb runner for the RTL tops used by cocotb tests.

Usage:
    cd <project_root>
    python tb/cocotb/run_cocotb.py [--windows N]

The runner:
    1. Compiles all rtl_final/*.sv → Verilator model
    2. Runs either the SPI MAE regression or the non-SPI latency test
    3. Prints the selected test's results
"""

import argparse
import os
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent.parent
RTL_DIR = ROOT / "rtl_final"
RESULTS_XML = ROOT / "sim_build" / "results.xml"

sys.path.insert(0, str(ROOT))
from tb.golden.artifact_paths import SPI_EVAL_DIR, STREAM_EVAL_DIR


def gather_sv_files() -> list[str]:
    """Collect all SystemVerilog source files in compile order (pkg first)."""
    pkg = sorted(RTL_DIR.glob("pkg/*.sv"))
    rest = sorted(
        f
        for f in RTL_DIR.rglob("*.sv")
        if "pkg" not in f.parts
        and f.stem != "synth_wrapper"  # skip synthesis-only wrapper
    )
    return [str(f) for f in pkg + rest]


def _scrub_xilinx_runtime_env() -> None:
    """Remove Xilinx runtime library overrides that break Verilator binaries."""
    ld_library_path = os.environ.get("LD_LIBRARY_PATH")
    if not ld_library_path:
        return

    kept_entries = [
        entry
        for entry in ld_library_path.split(":")
        if entry and "Xilinx" not in entry and "Vitis" not in entry and "Vivado" not in entry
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

    return all(tc.find("failure") is None and tc.find("error") is None for tc in testcases)


def main() -> int:
    parser = argparse.ArgumentParser(description="cocotb/Verilator runner")
    parser.add_argument(
        "--windows",
        type=int,
        default=200,
        help="Total streamed samples after warmup start (default: 200 -> 136 inferences)",
    )
    parser.add_argument(
        "--waves",
        action="store_true",
        help="Record Verilator waveforms for the test run",
    )
    parser.add_argument(
        "--banked",
        action="store_true",
        help="Use banked TCN weight memories and bank-split hex files",
    )
    parser.add_argument(
        "--latency",
        action="store_true",
        help="Run the direct non-SPI inference latency test on system_top_stream_pl",
    )
    args = parser.parse_args()

    try:
        from cocotb_tools.runner import get_runner
    except ImportError:
        sys.exit("ERROR: cocotb not installed. Run: pip install cocotb")

    runner = get_runner("verilator")
    _scrub_xilinx_runtime_env()

    sv_files = gather_sv_files()

    # The WEIGHT_HEX_DIR needs a trailing slash for {dir, filename} concatenation
    hex_dir = str(SPI_EVAL_DIR) + "/"
    tcn_bank_hex_dir = (str(STREAM_EVAL_DIR) + "/") if args.banked else ""
    hdl_toplevel = "system_top_stream_pl" if args.latency else "system_top_spi"
    test_module = "test_inference_latency" if args.latency else "test_spi_mae"

    runner.build(
        verilog_sources=sv_files,
        hdl_toplevel=hdl_toplevel,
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
            # String parameters need special quoting for Verilator -G
            f'-GWEIGHT_HEX_DIR="{hex_dir}"',
            f'-GTCN_BANK_HEX_DIR="{tcn_bank_hex_dir}"',
        ],
        parameters={
            "D_OUT": 7,
            "N_PAR": 8,
            "USE_INTERNAL_WEIGHT_MEM": 1,
            "USE_BANKED_TCN_WEIGHT_MEM": 1 if args.banked else 0,
        },
    )

    os.environ["STREAM_SAMPLES"] = str(args.windows)

    try:
        runner.test(
            hdl_toplevel=hdl_toplevel,
            test_module=test_module,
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
