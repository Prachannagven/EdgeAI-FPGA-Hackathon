#!/usr/bin/env python3
"""
Python reference for TCN backbone testing.
Generates test vectors and expected outputs.
"""

import numpy as np
import struct


SPI_EVAL_DIR = "weights/quantized_weights/golden/spi_eval"


def read_hex_file(filename):
    """Read hex file and return list of signed integers"""
    values = []
    try:
        with open(filename, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    v = int(line, 16)
                    # Convert to signed 16-bit
                    if v >= 0x8000:
                        v -= 0x10000
                    values.append(v)
    except:
        pass
    return values


def write_hex_file(filename, values, width=16):
    """Write values to hex file"""
    with open(filename, "w") as f:
        for v in values:
            if width == 16:
                v_unsigned = v & 0xFFFF
                f.write(f"{v_unsigned:04x}\n")
            else:
                v_unsigned = v & 0xFFFFFFFF
                f.write(f"{v_unsigned:08x}\n")


def simple_tcn_forward(
    input_seq,
    weights_c1,
    bias_c1,
    weights_c2,
    bias_c2,
    in_frac=8,
    w_frac=8,
    out_frac=8,
    dilation=1,
):
    """
    Simple TCN-like operation: causal conv1d with residual

    input_seq: list of T_LEN values
    weights: conv1d kernel (K values per channel)
    """
    T = len(input_seq)
    K = 3  # kernel size

    shift = in_frac + w_frac - out_frac

    output = []
    for t in range(T):
        acc = 0
        # Causal: only use t, t-1, t-2 (with dilation)
        for k in range(K):
            idx = t - k * dilation
            if idx >= 0 and idx < T:
                acc += weights_c1[k] * input_seq[idx]

        acc = (acc >> shift) + bias_c1[0]

        # ReLU
        if acc < 0:
            acc = 0

        # Clip to int16
        acc = max(-32768, min(32767, acc))
        output.append(acc)

    return output


def test_tcn_basic():
    """Simple test case for TCN-like operation"""
    print("=== TCN Basic Test ===")

    # Very simple case: 1 input channel, 1 output channel
    T_LEN = 8
    K = 3

    # Input sequence
    input_seq = [100, 200, -100, 50, 0, -50, 100, 200]

    # Simple weights
    weights_c1 = [1, 2, 1]  # [w0, w1, w2]
    bias_c1 = [10]

    # Compute
    output = simple_tcn_forward(
        input_seq, weights_c1, bias_c1, None, None, in_frac=8, w_frac=8, out_frac=8
    )

    print(f"Input:  {input_seq}")
    print(f"Output: {output}")

    # Save test vectors
    write_hex_file("tb/test_tcn/input.hex", input_seq)
    write_hex_file("tb/test_tcn/expected.hex", output)

    return input_seq, output


def load_golden_tcn():
    """Load golden TCN data from spi_eval"""
    print("\n=== Loading Golden TCN Data ===")

    # Load input (64 samples)
    input_data = read_hex_file(f"{SPI_EVAL_DIR}/dbg_p0_tcn_input.hex")
    print(f"TCN input: {len(input_data)} samples")

    # Load golden outputs from each block
    b0_out = read_hex_file(f"{SPI_EVAL_DIR}/dbg_p0_tcn_b0_out.hex")
    b1_out = read_hex_file(f"{SPI_EVAL_DIR}/dbg_p0_tcn_b1_out.hex")
    b2_out = read_hex_file(f"{SPI_EVAL_DIR}/dbg_p0_tcn_b2_out.hex")
    pool = read_hex_file(f"{SPI_EVAL_DIR}/dbg_p0_pool.hex")

    print(f"B0 output: {len(b0_out)} values")
    print(f"B1 output: {len(b1_out)} values")
    print(f"B2 output: {len(b2_out)} values")
    print(f"Pool output: {len(pool)} values")

    if input_data:
        write_hex_file("tb/test_tcn/golden_input.hex", input_data)
    if b0_out:
        write_hex_file("tb/test_tcn/golden_b0.hex", b0_out)
    if pool:
        write_hex_file("tb/test_tcn/golden_pool.hex", pool)

    return input_data, b0_out, pool


def create_weight_files():
    """Create weight files from golden for testing"""
    print("\n=== Creating Weight Files ===")

    # Block 0 weights
    for name in ["b0_c1_w", "b0_c1_b", "b0_c2_w", "b0_c2_b", "b0_sk_w", "b0_sk_b"]:
        data = read_hex_file(f"{SPI_EVAL_DIR}/{name}.hex")
        if data:
            print(f"Loaded {name}: {len(data)} values")

    # FNN weights
    for name in [
        "fnn_l0_w",
        "fnn_l0_b",
        "fnn_l1_w",
        "fnn_l1_b",
        "fnn_l2_w",
        "fnn_l2_b",
    ]:
        data = read_hex_file(f"{SPI_EVAL_DIR}/{name}.hex")
        if data:
            print(f"Loaded {name}: {len(data)} values")


if __name__ == "__main__":
    import os

    os.makedirs("tb/test_tcn", exist_ok=True)

    # Run tests
    test_tcn_basic()
    load_golden_tcn()
    create_weight_files()

    print("\nTCN test vectors generated!")
