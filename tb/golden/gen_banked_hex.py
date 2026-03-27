#!/usr/bin/env python3
"""Split flat TCN weight hex files into N_PAR=8 banked files for Vivado synthesis.

Each bank p (0..7) gets its own hex file with suffix .bN containing
the slice of the flat weight array that bank p's BRAM should hold.

The mapping matches the remap_idx function in system_top_stream.sv:
    grp = addr // taps
    flat_idx = (grp * N_PAR + lane) * taps + (addr % taps)
"""
import argparse
from pathlib import Path
import sys

N_PAR = 8
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "tb" / "golden"))
from artifact_paths import STREAM_EVAL_DIR

# (hex_filename, taps, total_count, bank_depth)
TCN_WEIGHTS = [
    ("b0_c1_w.hex", 3, 192, 24),
    ("b0_c2_w.hex", 192, 12288, 1536),
    ("b0_sk_w.hex", 1, 64, 8),
    ("b1_c1_w.hex", 192, 12288, 1536),
    ("b1_c2_w.hex", 192, 12288, 1536),
    ("b2_c1_w.hex", 192, 12288, 1536),
    ("b2_c2_w.hex", 192, 12288, 1536),
]


def remap_idx(addr: int, lane: int, taps: int) -> int:
    """Map (bank_addr, lane) to flat memory index — mirrors RTL remap_idx."""
    grp = addr // taps
    return (grp * N_PAR + lane) * taps + (addr % taps)


def split_to_banks(
    hex_file: Path, taps: int, total_count: int, bank_depth: int
) -> None:
    flat = hex_file.read_text().strip().split("\n")
    assert (
        len(flat) == total_count
    ), f"{hex_file.name}: expected {total_count} lines, got {len(flat)}"

    # Verify all flat indices are covered exactly once
    all_indices = set()
    for p in range(N_PAR):
        for addr in range(bank_depth):
            idx = remap_idx(addr, p, taps)
            assert (
                0 <= idx < total_count
            ), f"OOB: bank={p} addr={addr} -> flat_idx={idx}"
            all_indices.add(idx)
    assert (
        len(all_indices) == total_count
    ), f"Coverage mismatch: {len(all_indices)} != {total_count}"

    for p in range(N_PAR):
        bank_lines = []
        for addr in range(bank_depth):
            flat_idx = remap_idx(addr, p, taps)
            bank_lines.append(flat[flat_idx])

        bank_file = hex_file.parent / f"{hex_file.name}.b{p}"
        bank_file.write_text("\n".join(bank_lines) + "\n")
        print(f"  {bank_file.name}: {len(bank_lines)} lines")


def main():
    parser = argparse.ArgumentParser(description="Generate banked TCN hex files from flat hex weights")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=STREAM_EVAL_DIR,
        help="Directory containing flat TCN weight hex files (default: weights/quantized_weights/golden/stream_eval)",
    )
    args = parser.parse_args()

    out_dir = args.input_dir.resolve()
    for name, taps, total, bank_depth in TCN_WEIGHTS:
        hex_path = out_dir / name
        if not hex_path.exists():
            print(f"ERROR: {hex_path} not found")
            return 1
        print(f"Splitting {name} (taps={taps}, total={total}, bank_depth={bank_depth})")
        split_to_banks(hex_path, taps, total, bank_depth)

    print("\nAll banked hex files generated successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
