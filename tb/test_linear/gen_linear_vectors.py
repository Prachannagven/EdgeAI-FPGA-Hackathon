#!/usr/bin/env python3
"""
Python reference for testing the linear_layer module.
Generates test vectors and expected outputs.
"""

import numpy as np


SPI_EVAL_DIR = "weights/quantized_weights/golden/spi_eval"


def relu(x):
    return max(0, x)


def quantize_to_int16(value):
    """Quantize to INT16 with saturation"""
    return max(-32768, min(32767, int(value)))


def linear_layer_reference(
    input_vec, weights, bias, in_frac=8, w_frac=8, out_frac=8, use_relu=False
):
    """
    Reference implementation of linear_layer:
    y = quantize(relu_if_en((W @ x + b), shift))
    """
    shift = in_frac + w_frac - out_frac

    # Compute matmul: W @ x + b
    # weights: shape (D_OUT, D_IN), stored as row-major in BRAM
    # input_vec: shape (D_IN,)
    # bias: shape (D_OUT,)

    result = []
    for oc in range(len(bias)):
        acc = bias[oc]
        for ic in range(len(input_vec)):
            acc += weights[oc][ic] * input_vec[ic]

        # Shift and round
        acc_shifted = acc >> shift

        # Apply ReLU if enabled
        if use_relu:
            acc_shifted = relu(acc_shifted)

        # Quantize to INT16
        result.append(quantize_to_int16(acc_shifted))

    return result


def generate_test_vectors():
    """Generate simple test vectors for linear layer"""

    # Small test case: D_IN=4, D_OUT=3
    D_IN = 4
    D_OUT = 3

    # Simple weights (small integer values for easy verification)
    weights = [
        [1, 2, 3, 4],  # output 0
        [-1, 1, -1, 1],  # output 1
        [2, -2, 2, -2],  # output 2
    ]

    bias = [10, -5, 0]

    # Input: simple values
    input_vec = [100, 200, -100, 50]

    # Expected output (Q8->Q8, so no shift)
    expected = linear_layer_reference(
        input_vec, weights, bias, in_frac=8, w_frac=8, out_frac=8, use_relu=False
    )

    print("=== Linear Layer Reference Test ===")
    print(f"D_IN={D_IN}, D_OUT={D_OUT}")
    print(f"Input: {input_vec}")
    print(f"Weights: {weights}")
    print(f"Bias: {bias}")
    print(f"Expected output: {expected}")

    return input_vec, weights, bias, expected


def write_weight_hex(filename, weights, d_out, d_in):
    """Write weights in row-major order (row = output channel)"""
    with open(filename, "w") as f:
        for oc in range(d_out):
            for ic in range(d_in):
                w = weights[oc][ic]
                # Clamp to int16
                w_clamped = max(-32768, min(32767, w))
                f.write(f"{w_clamped & 0xFFFF:04x}\n")
    print(f"Wrote {d_out * d_in} weights to {filename}")


def write_bias_hex(filename, bias):
    """Write bias as 32-bit hex"""
    with open(filename, "w") as f:
        for b in bias:
            f.write(f"{b & 0xFFFFFFFF:08x}\n")
    print(f"Wrote {len(bias)} biases to {filename}")


def write_input_hex(filename, input_vec):
    """Write input as 16-bit hex"""
    with open(filename, "w") as f:
        for x in input_vec:
            x_clamped = max(-32768, min(32767, x))
            f.write(f"{x_clamped & 0xFFFF:04x}\n")
    print(f"Wrote {len(input_vec)} inputs to {filename}")


def write_expected_hex(filename, expected):
    """Write expected output as 16-bit hex"""
    with open(filename, "w") as f:
        for e in expected:
            e_clamped = max(-32768, min(32767, e))
            f.write(f"{e_clamped & 0xFFFF:04x}\n")
    print(f"Wrote {len(expected)} expected to {filename}")


def generate_fnn_l0_vectors():
    """Generate test vectors using FNN L0 dimensions (D_IN=88, D_OUT=128)"""
    # Load actual weights from golden files
    print("\n=== Loading FNN L0 weights from golden ===")

    # Read weights (56320 = 128 * 440 = 128 * 440, so D_IN=440?? Wait)
    # Actually let's check the file size
    # fnn_l0_w.hex has 56320 lines
    # L0: D_IN=88, D_OUT=128, so 128*88 = 11264 weights

    weights = []
    try:
        with open(f"{SPI_EVAL_DIR}/fnn_l0_w.hex", "r") as f:
            for line in f:
                w = int(line.strip(), 16)
                # Convert from unsigned to signed
                if w >= 0x8000:
                    w -= 0x10000
                weights.append(w)
        print(f"Loaded {len(weights)} weight values")
    except:
        print("Could not load golden weights, generating small test case")
        return None

    # L0: D_IN=88, D_OUT=128
    D_IN = 88
    D_OUT = 128

    if len(weights) >= D_OUT * D_IN:
        weights_matrix = []
        for oc in range(D_OUT):
            row = weights[oc * D_IN : (oc + 1) * D_IN]
            weights_matrix.append(row)

        # Load bias
        bias = []
        with open(f"{SPI_EVAL_DIR}/fnn_l0_b.hex", "r") as f:
            for line in f:
                b = int(line.strip(), 16)
                if b >= 0x80000000:
                    b -= 0x100000000
                bias.append(b)

        # Generate random input
        np.random.seed(42)
        input_vec = np.random.randint(-1000, 1000, D_IN).tolist()

        # Compute expected
        expected = linear_layer_reference(
            input_vec,
            weights_matrix,
            bias,
            in_frac=8,
            w_frac=8,
            out_frac=8,
            use_relu=True,
        )

        print(f"Input generated: {input_vec[:10]}...")
        print(f"Expected output sample: {expected[:5]}...")

        return input_vec, weights_matrix, bias, expected

    return None


if __name__ == "__main__":
    # Generate small test case
    input_vec, weights, bias, expected = generate_test_vectors()

    # Write test vectors
    write_weight_hex("tb/test_linear/weights_small.hex", weights, 3, 4)
    write_bias_hex("tb/test_linear/bias_small.hex", bias)
    write_input_hex("tb/test_linear/input_small.hex", input_vec)
    write_expected_hex("tb/test_linear/expected_small.hex", expected)

    # Try to load FNN L0 if available
    result = generate_fnn_l0_vectors()
    if result:
        input_vec, weights, bias, expected = result
        write_weight_hex("tb/test_linear/fnn_l0_w.hex", weights, 128, 88)
        write_bias_hex("tb/test_linear/fnn_l0_b.hex", bias)
        write_input_hex("tb/test_linear/fnn_l0_input.hex", input_vec)
        write_expected_hex("tb/test_linear/fnn_l0_expected.hex", expected)

    print("\nLinear layer test vectors generated!")
