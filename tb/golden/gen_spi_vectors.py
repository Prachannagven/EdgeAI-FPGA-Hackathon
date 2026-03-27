"""gen_spi_vectors.py — Generate golden test vectors for SPI-top testbench.

Re-uses the integer-only forward pass from gen_stream_eval_vectors.py and
produces hex files suitable for tb_system_top_spi.sv:

  tb/golden/spi_eval/
    stream_words.hex          — 64-bit stimulus words ($readmemh, one per line)
    expected_pred_stream.hex  — 112-bit packed predictions (7 x INT16)
    expected_pred_timestamp.hex — 48-bit timestamps
    spi_miso_frames.hex       — 168-bit expected MISO frames per prediction
    manifest.json             — test configuration metadata
    <weight>.hex              — weight memory init files (copied from stream_eval)

Usage:
  python tb/golden/gen_spi_vectors.py \\
      [--weights-npz weights/quantized_weights/tcnlite_int16.npz] \\
      [--meta weights/quantized_weights/tcnlite_int16_meta.json] \\
      [--out-dir tb/golden/spi_eval] \\
      [--n-samples 180] [--seed 42] [--checkpoints 99,139,179]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

# Reuse all integer primitives and helpers from the stream eval generator
ROOT = Path(__file__).resolve().parent.parent.parent
import sys

sys.path.insert(0, str(ROOT / "tb" / "golden"))
from artifact_paths import INT16_META_JSON, INT16_WEIGHTS_NPZ, SPI_EVAL_DIR
from gen_stream_eval_vectors import (
    asr_round,
    build_stream_inputs,
    compute_aug_features,
    int_avg_pool,
    int_conv1d,
    int_linear,
    int_relu,
    int_residual_add,
    integer_forward_from_int,
    pack_pred,
    sat,
    twos_hex,
    write_weight_hex,
)


def build_miso_frame(has_pred: bool, pred_stream_112: int, timestamp_48: int) -> int:
    """Build a 168-bit MISO frame as loaded by spi_slave on CS_n falling edge.

    Layout (MSB first):
      bit[167]     = has_prediction
      bit[166:160] = 0 (padding)
      bit[159:48]  = pred_stream[111:0]
      bit[47:0]    = pred_timestamp[47:0]
    """
    frame = 0
    if has_pred:
        frame |= 1 << 167
    frame |= (pred_stream_112 & ((1 << 112) - 1)) << 48
    frame |= timestamp_48 & ((1 << 48) - 1)
    return frame


def integer_forward_verbose(
    qweights: dict,
    scales: dict,
    x_tcn_int: np.ndarray,
    x_aug_int: np.ndarray,
    out_dir: Path,
    pred_idx: int,
) -> np.ndarray:
    """Same as integer_forward_from_int but dumps every intermediate to hex files."""
    bits = 16
    x_int = x_tcn_int[np.newaxis, np.newaxis, :].astype(np.int64)
    x_aug = x_aug_int[np.newaxis, :].astype(np.int64)
    cur_frac = scales["input_tcn"]["a_frac_bits"]
    aug_frac = scales["input_aug"]["a_frac_bits"]

    # Dump TCN input (64 samples, Q12)
    _dump_signed16(out_dir / f"dbg_p{pred_idx}_tcn_input.hex", x_int[0, 0, :])

    for i in range(3):
        p = f"tcn.b{i}"
        d = 2**i

        if f"{p}.skip.weight" in qweights:
            skip_wf = scales[f"{p}.skip"]["w_frac_bits"]
            skip_af = scales[f"{p}.skip"]["a_frac_bits"]
            residual = int_conv1d(x_int, qweights[f"{p}.skip.weight"], qweights[f"{p}.skip.bias"], 1, cur_frac, skip_wf, skip_af, bits)
            skip_frac = skip_af
        else:
            residual = x_int
            skip_frac = cur_frac

        c1_wf = scales[f"{p}.conv1"]["w_frac_bits"]
        c1_af = scales[f"{p}.conv1"]["a_frac_bits"]
        x_int = int_conv1d(x_int, qweights[f"{p}.conv1.weight"], qweights[f"{p}.conv1.bias"], d, cur_frac, c1_wf, c1_af, bits)
        x_int = int_relu(x_int)

        c2_wf = scales[f"{p}.conv2"]["w_frac_bits"]
        c2_af = scales[f"{p}.conv2"]["a_frac_bits"]
        x_int = int_conv1d(x_int, qweights[f"{p}.conv2.weight"], qweights[f"{p}.conv2.bias"], d, c1_af, c2_wf, c2_af, bits)

        t = min(x_int.shape[-1], residual.shape[-1])
        out_frac = scales[f"{p}.out"]["a_frac_bits"]
        x_int = int_residual_add(x_int[..., :t], residual[..., :t], c2_af, skip_frac, out_frac, bits)
        x_int = int_relu(x_int)
        cur_frac = out_frac

        # Dump after each TCN block: shape (1, C, T)
        _dump_signed16(out_dir / f"dbg_p{pred_idx}_tcn_b{i}_out.hex", x_int[0].flatten())

    pool_frac = scales["pool"]["a_frac_bits"]
    x_pool = int_avg_pool(x_int, x_int.shape[-1], cur_frac, pool_frac, bits)
    cur_frac = pool_frac

    # Dump pool output: shape (1, C) — 64 values
    _dump_signed16(out_dir / f"dbg_p{pred_idx}_pool.hex", x_pool[0].flatten())

    concat_frac = scales["concat"]["a_frac_bits"]
    pool_shift = cur_frac - concat_frac
    if pool_shift > 0:
        tcn_part = sat(asr_round(x_pool, pool_shift), bits)
    elif pool_shift < 0:
        tcn_part = sat(x_pool.astype(np.int64) << (-pool_shift), bits)
    else:
        tcn_part = x_pool

    aug_shift = aug_frac - concat_frac
    if aug_shift > 0:
        aug_part = sat(asr_round(x_aug, aug_shift), bits)
    elif aug_shift < 0:
        aug_part = sat(x_aug.astype(np.int64) << (-aug_shift), bits)
    else:
        aug_part = x_aug

    x_int = np.concatenate([tcn_part, aug_part], axis=-1)
    cur_frac = concat_frac

    # Dump concat: 88 values (64 pool + 24 aug), all Q11
    _dump_signed16(out_dir / f"dbg_p{pred_idx}_concat.hex", x_int[0].flatten())

    for j, name in enumerate(["fnn.0", "fnn.1", "fnn.2"]):
        w_frac = scales[name]["w_frac_bits"]
        a_frac = scales[name]["a_frac_bits"]
        x_int = int_linear(x_int, qweights[f"{name}.weight"], qweights[f"{name}.bias"], cur_frac, w_frac, a_frac, bits)
        if j < 2:
            x_int = int_relu(x_int)
        cur_frac = a_frac

        # Dump FNN layer output
        _dump_signed16(out_dir / f"dbg_p{pred_idx}_fnn_l{j}.hex", x_int[0].flatten())

    return x_int[0].astype(np.int64)


def _dump_signed16(path: Path, arr: np.ndarray) -> None:
    """Write an array of signed int16 values as hex (2's complement, 4 hex digits)."""
    lines = []
    for v in arr.flatten():
        lines.append(twos_hex(int(v), 16))
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights-npz",
        default=str(INT16_WEIGHTS_NPZ),
    )
    parser.add_argument(
        "--meta",
        default=str(INT16_META_JSON),
    )
    parser.add_argument("--out-dir", default=str(SPI_EVAL_DIR))
    parser.add_argument("--n-samples", type=int, default=180)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoints", default="63")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load quantized weights and scales
    qnpz = np.load(args.weights_npz)
    qweights = {k: qnpz[k] for k in qnpz.files}
    with open(args.meta) as fh:
        scales = json.load(fh)

    # Write weight hex files for internal BRAM init
    write_weight_hex(out_dir, qweights)

    # Build deterministic input stream
    samples, timestamps, ts_fields = build_stream_inputs(args.n_samples, args.seed)
    checkpoints = sorted(
        {int(x.strip()) for x in args.checkpoints.split(",") if x.strip()}
    )
    if any(i < 63 or i >= args.n_samples for i in checkpoints):
        raise ValueError("All checkpoints must satisfy 63 <= idx < n_samples")
    checkpoint_set = set(checkpoints)

    # Pack 64-bit stream words: {timestamp[47:0], sample[15:0]}
    stream_words = [
        ((int(timestamps[i]) & ((1 << 48) - 1)) << 16) | (int(samples[i]) & 0xFFFF)
        for i in range(args.n_samples)
    ]
    (out_dir / "stream_words.hex").write_text(
        "\n".join(f"{w:016x}" for w in stream_words) + "\n"
    )

    # Simulate the sliding-window + aug-feature + integer forward pass
    ring = np.zeros(64, dtype=np.int64)
    head = 0
    cnt = 0
    p_last = 0
    delta_last = 0
    delta_prev = 0
    delta_pp = 0

    pred_streams: list[int] = []
    pred_timestamps: list[int] = []
    pred_rows: list[list[int]] = []
    miso_frames: list[int] = []

    for i in range(args.n_samples):
        s = int(samples[i])
        prev_p_last = p_last

        ring[head] = s
        head = (head + 1) % 64
        if cnt < 64:
            cnt += 1

        p_last = s
        delta_pp = delta_prev
        delta_prev = delta_last
        delta_last = s - prev_p_last

        if cnt == 64 and i in checkpoint_set:
            window = np.array(
                [ring[(head + j) % 64] for j in range(64)], dtype=np.int64
            )
            aug = compute_aug_features(
                window, ts_fields[i], p_last, delta_last, delta_pp
            )

            # Dump window and aug features for debug
            pidx = len(pred_streams)
            _dump_signed16(out_dir / f"dbg_p{pidx}_window.hex", window)
            _dump_signed16(out_dir / f"dbg_p{pidx}_aug.hex", aug)

            # Also dump the aug_feature_compute-equivalent computation
            # (after clear_buffer, p_last/delta start from 0, pushed 64 samples)
            hw_p_last = 0
            hw_delta_last = 0
            hw_delta_prev = 0
            hw_delta_pp = 0
            for wi in range(64):
                prev_hw = hw_p_last
                hw_p_last = int(window[wi])
                hw_delta_pp = hw_delta_prev
                hw_delta_prev = hw_delta_last
                hw_delta_last = hw_p_last - prev_hw
            aug_hw = compute_aug_features(
                window, ts_fields[i], hw_p_last, hw_delta_last, hw_delta_pp
            )
            _dump_signed16(out_dir / f"dbg_p{pidx}_aug_hw.hex", aug_hw)
            print(f"  aug diff (py vs hw-sim): {np.max(np.abs(aug - aug_hw))}")
            for k in range(24):
                if aug[k] != aug_hw[k]:
                    print(f"    aug[{k}]: py={int(aug[k])} hw={int(aug_hw[k])}")

            # Verbose forward pass with intermediate dumps
            y_int = integer_forward_verbose(qweights, scales, window, aug_hw, out_dir, pidx)
            # Also run with py-style aug for comparison
            y_int_py = integer_forward_from_int(qweights, scales, window, aug)
            print(f"  y_int (hw-aug): {[int(v) for v in y_int]}")
            print(f"  y_int (py-aug): {[int(v) for v in y_int_py]}")

            pred_rows.append([int(v) for v in y_int.tolist()])
            ps = pack_pred(y_int)
            ts = int(timestamps[i])
            pred_streams.append(ps)
            pred_timestamps.append(ts)
            miso_frames.append(build_miso_frame(True, ps, ts))

    # Write golden outputs
    (out_dir / "expected_pred_stream.hex").write_text(
        "\n".join(f"{v:028x}" for v in pred_streams) + "\n"
    )
    (out_dir / "expected_pred_timestamp.hex").write_text(
        "\n".join(f"{v:012x}" for v in pred_timestamps) + "\n"
    )
    (out_dir / "spi_miso_frames.hex").write_text(
        "\n".join(f"{v:042x}" for v in miso_frames) + "\n"
    )

    # CSV for human inspection
    with open(out_dir / "expected_pred_int.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(
            [
                "pred_idx",
                "timestamp_hex",
                "y0",
                "y1",
                "y2",
                "y3",
                "y4",
                "y5",
                "y6",
                "pred_stream_hex",
                "miso_frame_hex",
            ]
        )
        for i, vals in enumerate(pred_rows):
            wr.writerow(
                [
                    i,
                    f"{pred_timestamps[i]:012x}",
                    *vals,
                    f"{pred_streams[i]:028x}",
                    f"{miso_frames[i]:042x}",
                ]
            )

    manifest = {
        "n_samples": args.n_samples,
        "n_predictions": len(pred_streams),
        "seed": args.seed,
        "checkpoints": checkpoints,
        "input_frac": scales["input_tcn"]["a_frac_bits"],
        "output_frac": scales["fnn.2"]["a_frac_bits"],
        "spi_mode": 0,
        "spi_word_bits": 64,
        "miso_frame_bits": 168,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"Wrote SPI test vectors and weights to {out_dir}")
    print(f"Samples: {args.n_samples}, predictions: {len(pred_streams)}")
    for i in range(min(5, len(pred_streams))):
        print(f"  pred[{i}] ts={pred_timestamps[i]:012x} stream={pred_streams[i]:028x}")
        print(f"          miso_frame={miso_frames[i]:042x}")


if __name__ == "__main__":
    main()
