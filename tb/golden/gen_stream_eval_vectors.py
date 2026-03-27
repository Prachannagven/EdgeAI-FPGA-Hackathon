from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime, timedelta
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "tb" / "golden"))
from artifact_paths import INT16_META_JSON, INT16_WEIGHTS_NPZ, STREAM_EVAL_DIR


LUT_MONTH_SIN = [1024, 1774, 2048, 1774, 1024, 0, -1024, -1774, -2048, -1774, -1024, 0]
LUT_MONTH_COS = [1774, 1024, 0, -1024, -1774, -2048, -1774, -1024, 0, 1024, 1774, 2048]
LUT_WEEK_SIN = [247, 490, 726, 952, 1163, 1358, 1533, 1685, 1813, 1915, 1988, 2033, 2048, 2033, 1988, 1915, 1813, 1685, 1533, 1358, 1163, 952, 726, 490, 247, 0, -247, -490, -726, -952, -1163, -1358, -1533, -1685, -1813, -1915, -1988, -2033, -2048, -2033, -1988, -1915, -1813, -1685, -1533, -1358, -1163, -952, -726, -490, -247, 0]
LUT_WEEK_COS = [2033, 1988, 1915, 1813, 1685, 1533, 1358, 1163, 952, 726, 490, 247, 0, -247, -490, -726, -952, -1163, -1358, -1533, -1685, -1813, -1915, -1988, -2033, -2048, -2033, -1988, -1915, -1813, -1685, -1533, -1358, -1163, -952, -726, -490, -247, 0, 247, 490, 726, 952, 1163, 1358, 1533, 1685, 1813, 1915, 1988, 2033, 2048]
LUT_DOW_SIN = [0, 1601, 1997, 889, -889, -1997, -1601]
LUT_DOW_COS = [2048, 1277, -456, -1845, -1845, -456, 1277]
LUT_HOUR_SIN = [0, 530, 1024, 1448, 1774, 1978, 2048, 1978, 1774, 1448, 1024, 530, 0, -530, -1024, -1448, -1774, -1978, -2048, -1978, -1774, -1448, -1024, -530]
LUT_HOUR_COS = [2048, 1978, 1774, 1448, 1024, 530, 0, -530, -1024, -1448, -1774, -1978, -2048, -1978, -1774, -1448, -1024, -530, 0, 530, 1024, 1448, 1774, 1978]
LUT_MIN_SIN = [0, 214, 426, 633, 833, 1024, 1204, 1370, 1522, 1657, 1774, 1871, 1948, 2003, 2037, 2048, 2037, 2003, 1948, 1871, 1774, 1657, 1522, 1370, 1204, 1024, 833, 633, 426, 214, 0, -214, -426, -633, -833, -1024, -1204, -1370, -1522, -1657, -1774, -1871, -1948, -2003, -2037, -2048, -2037, -2003, -1948, -1871, -1774, -1657, -1522, -1370, -1204, -1024, -833, -633, -426, -214]
LUT_MIN_COS = [2048, 2037, 2003, 1948, 1871, 1774, 1657, 1522, 1370, 1204, 1024, 833, 633, 426, 214, 0, -214, -426, -633, -833, -1024, -1204, -1370, -1522, -1657, -1774, -1871, -1948, -2003, -2037, -2048, -2037, -2003, -1948, -1871, -1774, -1657, -1522, -1370, -1204, -1024, -833, -633, -426, -214, 0, 214, 426, 633, 833, 1024, 1204, 1370, 1522, 1657, 1774, 1871, 1948, 2003, 2037]
LUT_DAY_SIN = [412, 808, 1170, 1484, 1738, 1921, 2024, 2045, 1983, 1839, 1620, 1334, 994, 613, 207, -207, -613, -994, -1334, -1620, -1839, -1983, -2045, -2024, -1921, -1738, -1484, -1170, -808, -412, 0]
LUT_DAY_COS = [2006, 1882, 1681, 1411, 1083, 711, 310, -104, -513, -902, -1254, -1554, -1791, -1954, -2037, -2037, -1954, -1791, -1554, -1254, -902, -513, -104, 310, 711, 1083, 1411, 1681, 1882, 2006, 2048]


def clamp16(v: int) -> int:
    return max(-32768, min(32767, int(v)))


def sat(arr: np.ndarray, bits: int) -> np.ndarray:
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    return np.clip(arr, lo, hi)


def asr_round(arr: np.ndarray, shift: int) -> np.ndarray:
    if shift <= 0:
        return arr * (1 << (-shift))
    return (arr + (1 << (shift - 1))) >> shift


def int_conv1d(
    x_int: np.ndarray,
    w_int: np.ndarray,
    b_int: np.ndarray,
    dilation: int,
    in_frac: int,
    w_frac: int,
    out_frac: int,
    bits: int,
) -> np.ndarray:
    bsz, c_in, _ = x_int.shape
    c_out, _, k = w_int.shape
    pad = (k - 1) * dilation
    x_pad = np.pad(x_int.astype(np.int64), ((0, 0), (0, 0), (pad, 0)), mode="constant")
    t_out = x_pad.shape[-1] - (k - 1) * dilation
    acc = np.zeros((bsz, c_out, t_out), dtype=np.int64)
    w = w_int.astype(np.int64)
    for oc in range(c_out):
        for ic in range(c_in):
            for ki in range(k):
                ofs = ki * dilation
                acc[:, oc, :] += x_pad[:, ic, ofs : ofs + t_out] * w[oc, ic, ki]
        acc[:, oc, :] += b_int[oc].astype(np.int64)
    shift = in_frac + w_frac - out_frac
    return sat(asr_round(acc, shift), bits)


def int_linear(
    x_int: np.ndarray,
    w_int: np.ndarray,
    b_int: np.ndarray,
    in_frac: int,
    w_frac: int,
    out_frac: int,
    bits: int,
) -> np.ndarray:
    acc = x_int.astype(np.int64) @ w_int.astype(np.int64).T
    acc += b_int.astype(np.int64)[None, :]
    shift = in_frac + w_frac - out_frac
    return sat(asr_round(acc, shift), bits)


def int_avg_pool(x_int: np.ndarray, length: int, in_frac: int, out_frac: int, bits: int) -> np.ndarray:
    s = x_int.astype(np.int64).sum(axis=-1)
    recip = ((1 << 16) + length - 1) // length
    out = (s * recip) >> 16
    shift = in_frac - out_frac
    if shift > 0:
        out = asr_round(out, shift)
    elif shift < 0:
        out = out << (-shift)
    return sat(out, bits)


def int_residual_add(a_int: np.ndarray, b_int: np.ndarray, a_frac: int, b_frac: int, out_frac: int, bits: int) -> np.ndarray:
    a_shift = a_frac - out_frac
    b_shift = b_frac - out_frac
    a64 = a_int.astype(np.int64)
    b64 = b_int.astype(np.int64)
    if a_shift > 0:
        a64 = asr_round(a64, a_shift)
    elif a_shift < 0:
        a64 = a64 << (-a_shift)
    if b_shift > 0:
        b64 = asr_round(b64, b_shift)
    elif b_shift < 0:
        b64 = b64 << (-b_shift)
    return sat(a64 + b64, bits)


def int_relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0)


def twos_hex(value: int, bits: int) -> str:
    mask = (1 << bits) - 1
    return f"{(int(value) & mask):0{bits // 4}x}"


def pack_pred(y_int: np.ndarray) -> int:
    packed = 0
    for i in range(7):
        packed |= (int(y_int[i]) & 0xFFFF) << (16 * (6 - i))
    return packed


def compute_aug_features(window: np.ndarray, ts: tuple[int, int, int, int, int, int], p_last: int, delta_last: int, delta_pp: int) -> np.ndarray:
    month, day, hour, minute, dow, week = ts
    aug = np.zeros(24, dtype=np.int64)
    aug[0] = LUT_MONTH_SIN[month - 1]
    aug[1] = LUT_MONTH_COS[month - 1]
    aug[2] = LUT_WEEK_SIN[week - 1]
    aug[3] = LUT_WEEK_COS[week - 1]
    aug[4] = LUT_DOW_SIN[dow]
    aug[5] = LUT_DOW_COS[dow]
    aug[6] = LUT_HOUR_SIN[hour]
    aug[7] = LUT_HOUR_COS[hour]
    aug[8] = LUT_MIN_SIN[minute]
    aug[9] = LUT_MIN_COS[minute]
    aug[10] = LUT_DAY_SIN[day - 1]
    aug[11] = LUT_DAY_COS[day - 1]
    aug[12] = 1 << 11 if dow >= 5 else 0
    aug[13] = 1 << 11 if (hour >= 22 or hour < 6) else 0
    aug[14] = clamp16((delta_last + 1) >> 1)
    aug[15] = clamp16((delta_last - delta_pp + 1) >> 1)

    sl2, sl6, sl11 = int(window[-2]), int(window[-6]), int(window[-11])
    if p_last > 0:
        aug[21] = clamp16((sl2 + 1) >> 1)
        aug[22] = clamp16((sl6 + 1) >> 1)
        aug[23] = clamp16((sl11 + 1) >> 1)
    elif p_last < 0:
        aug[21] = clamp16((-sl2 + 1) >> 1)
        aug[22] = clamp16((-sl6 + 1) >> 1)
        aug[23] = clamp16((-sl11 + 1) >> 1)

    acc_sum = int(np.sum(window.astype(np.int64)))
    acc_sum_sq = int(np.sum(window.astype(np.int64) * window.astype(np.int64)))
    m = (acc_sum + 32) >> 6
    e_x2 = acc_sum_sq >> 6
    v = e_x2 - (m * m)
    vu = 0 if v <= 0 else min(int(v), 0xFFFF_FFFF)
    aug[16] = clamp16((m + 1) >> 1)
    aug[17] = clamp16(vu >> 13)
    aug[18] = clamp16(math.isqrt(vu) >> 1)
    aug[19] = clamp16((int(np.min(window)) + 1) >> 1)
    aug[20] = clamp16((int(np.max(window)) + 1) >> 1)
    return aug


def integer_forward_from_int(qweights: dict, scales: dict, x_tcn_int: np.ndarray, x_aug_int: np.ndarray) -> np.ndarray:
    bits = 16
    x_int = x_tcn_int[np.newaxis, np.newaxis, :].astype(np.int64)
    x_aug = x_aug_int[np.newaxis, :].astype(np.int64)
    cur_frac = scales["input_tcn"]["a_frac_bits"]
    aug_frac = scales["input_aug"]["a_frac_bits"]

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

    pool_frac = scales["pool"]["a_frac_bits"]
    x_int = int_avg_pool(x_int, x_int.shape[-1], cur_frac, pool_frac, bits)
    cur_frac = pool_frac

    concat_frac = scales["concat"]["a_frac_bits"]
    pool_shift = cur_frac - concat_frac
    if pool_shift > 0:
        tcn_part = sat(asr_round(x_int, pool_shift), bits)
    elif pool_shift < 0:
        tcn_part = sat(x_int.astype(np.int64) << (-pool_shift), bits)
    else:
        tcn_part = x_int

    aug_shift = aug_frac - concat_frac
    if aug_shift > 0:
        aug_part = sat(asr_round(x_aug, aug_shift), bits)
    elif aug_shift < 0:
        aug_part = sat(x_aug.astype(np.int64) << (-aug_shift), bits)
    else:
        aug_part = x_aug

    x_int = np.concatenate([tcn_part, aug_part], axis=-1)
    cur_frac = concat_frac

    for j, name in enumerate(["fnn.0", "fnn.1", "fnn.2"]):
        w_frac = scales[name]["w_frac_bits"]
        a_frac = scales[name]["a_frac_bits"]
        x_int = int_linear(x_int, qweights[f"{name}.weight"], qweights[f"{name}.bias"], cur_frac, w_frac, a_frac, bits)
        if j < 2:
            x_int = int_relu(x_int)
        cur_frac = a_frac
    return x_int[0].astype(np.int64)


def dump_hex(path: Path, values: np.ndarray, bits: int) -> None:
    path.write_text("\n".join(twos_hex(int(v), bits) for v in values.reshape(-1)) + "\n")


def write_weight_hex(out_dir: Path, qweights: dict) -> None:
    # Conv weight keys that need K-dimension flip: RTL convention is
    # w[oc,ic,k] * x[t - k*D] (k=0 = newest sample), whereas PyTorch
    # stores w[oc,ic,k] paired with the oldest sample at k=0.
    # Flipping the K-axis of conv weights makes the RTL compute the
    # same function as the trained PyTorch model.
    conv_keys = {
        "tcn.b0.conv1.weight", "tcn.b0.conv2.weight",
        "tcn.b1.conv1.weight", "tcn.b1.conv2.weight",
        "tcn.b2.conv1.weight", "tcn.b2.conv2.weight",
    }
    mapping = {
        "tcn.b0.conv1.weight": ("b0_c1_w.hex", 16),
        "tcn.b0.conv1.bias": ("b0_c1_b.hex", 32),
        "tcn.b0.conv2.weight": ("b0_c2_w.hex", 16),
        "tcn.b0.conv2.bias": ("b0_c2_b.hex", 32),
        "tcn.b0.skip.weight": ("b0_sk_w.hex", 16),
        "tcn.b0.skip.bias": ("b0_sk_b.hex", 32),
        "tcn.b1.conv1.weight": ("b1_c1_w.hex", 16),
        "tcn.b1.conv1.bias": ("b1_c1_b.hex", 32),
        "tcn.b1.conv2.weight": ("b1_c2_w.hex", 16),
        "tcn.b1.conv2.bias": ("b1_c2_b.hex", 32),
        "tcn.b2.conv1.weight": ("b2_c1_w.hex", 16),
        "tcn.b2.conv1.bias": ("b2_c1_b.hex", 32),
        "tcn.b2.conv2.weight": ("b2_c2_w.hex", 16),
        "tcn.b2.conv2.bias": ("b2_c2_b.hex", 32),
        "fnn.0.weight": ("fnn_l0_w.hex", 16),
        "fnn.0.bias": ("fnn_l0_b.hex", 32),
        "fnn.1.weight": ("fnn_l1_w.hex", 16),
        "fnn.1.bias": ("fnn_l1_b.hex", 32),
        "fnn.2.weight": ("fnn_l2_w.hex", 16),
        "fnn.2.bias": ("fnn_l2_b.hex", 32),
    }
    for key, (name, bits) in mapping.items():
        data = qweights[key]
        if key in conv_keys:
            data = np.ascontiguousarray(data[:, :, ::-1])
        dump_hex(out_dir / name, data, bits)


def build_stream_inputs(n_samples: int, seed: int) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, int, int, int, int]]]:
    rng = np.random.default_rng(seed)
    samples = np.zeros(n_samples, dtype=np.int64)
    timestamps = np.zeros(n_samples, dtype=np.int64)
    ts_fields: list[tuple[int, int, int, int, int, int]] = []

    current = 0
    t = datetime(2025, 1, 1, 0, 0)
    for i in range(n_samples):
        current = int(round(0.97 * current + rng.normal(0, 450)))
        current = max(-12000, min(12000, current))
        samples[i] = current

        week = min(52, int(t.isocalendar().week))
        dow = int(t.weekday())
        fields = (t.month, t.day, t.hour, t.minute, dow, week)
        ts_fields.append(fields)

        ts48 = (
            (fields[0] & 0xFF) << 40
            | (fields[1] & 0xFF) << 32
            | (fields[2] & 0xFF) << 24
            | (fields[3] & 0xFF) << 16
            | (fields[4] & 0xFF) << 8
            | (fields[5] & 0xFF)
        )
        timestamps[i] = ts48
        t = t + timedelta(minutes=1)

    return samples, timestamps, ts_fields


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights-npz", default=str(INT16_WEIGHTS_NPZ))
    parser.add_argument("--meta", default=str(INT16_META_JSON))
    parser.add_argument("--out-dir", default=str(STREAM_EVAL_DIR))
    parser.add_argument("--n-samples", type=int, default=180)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--checkpoints", default="99,139,179")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    qnpz = np.load(args.weights_npz)
    qweights = {k: qnpz[k] for k in qnpz.files}
    with open(args.meta) as fh:
        scales = json.load(fh)

    write_weight_hex(out_dir, qweights)

    samples, timestamps, ts_fields = build_stream_inputs(args.n_samples, args.seed)
    checkpoints = sorted({int(x.strip()) for x in args.checkpoints.split(",") if x.strip() != ""})
    if any(i < 63 or i >= args.n_samples for i in checkpoints):
        raise ValueError("All checkpoints must satisfy 63 <= idx < n_samples")
    checkpoint_set = set(checkpoints)

    stream_words = [((int(timestamps[i]) & ((1 << 48) - 1)) << 16) | (int(samples[i]) & 0xFFFF) for i in range(args.n_samples)]
    (out_dir / "stream_words.hex").write_text("\n".join(f"{w:016x}" for w in stream_words) + "\n")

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
            window = np.array([ring[(head + j) % 64] for j in range(64)], dtype=np.int64)
            aug = compute_aug_features(window, ts_fields[i], p_last, delta_last, delta_pp)
            y_int = integer_forward_from_int(qweights, scales, window, aug)
            pred_rows.append([int(v) for v in y_int.tolist()])
            pred_streams.append(pack_pred(y_int))
            pred_timestamps.append(int(timestamps[i]))

    (out_dir / "expected_pred_stream.hex").write_text("\n".join(f"{v:028x}" for v in pred_streams) + "\n")
    (out_dir / "expected_pred_timestamp.hex").write_text("\n".join(f"{v:012x}" for v in pred_timestamps) + "\n")

    if len(pred_streams) != len(checkpoints):
        raise RuntimeError(
            f"Expected {len(checkpoints)} predictions from checkpoints but generated {len(pred_streams)}"
        )

    with open(out_dir / "expected_pred_int.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["pred_idx", "timestamp_hex", "y0", "y1", "y2", "y3", "y4", "y5", "y6", "pred_stream_hex"])
        for i, vals in enumerate(pred_rows):
            wr.writerow([i, f"{pred_timestamps[i]:012x}", *vals, f"{pred_streams[i]:028x}"])

    manifest = {
        "n_samples": args.n_samples,
        "n_predictions": len(pred_streams),
        "seed": args.seed,
        "checkpoints": checkpoints,
        "input_frac": scales["input_tcn"]["a_frac_bits"],
        "output_frac": scales["fnn.2"]["a_frac_bits"],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"Wrote vectors and weights to {out_dir}")
    print(f"Samples: {args.n_samples}, predictions: {len(pred_streams)}")
    for i in range(min(5, len(pred_streams))):
        print(f"pred[{i:03d}] ts={pred_timestamps[i]:012x} stream={pred_streams[i]:028x}")


if __name__ == "__main__":
    main()
