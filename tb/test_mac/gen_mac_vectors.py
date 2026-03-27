#!/usr/bin/env python3
"""
Python reference for testing the MAC (Multiply-Accumulate) unit.
Generates test vectors and expected outputs.
"""

import random
import numpy as np


def test_mac():
    """Test MAC operation: acc = acc + a * b"""

    # Simple test cases
    test_cases = [
        # (a, b, initial_acc, expected_acc)
        (100, 200, 0, 20000),  # 100 * 200 = 20000
        (-100, 200, 0, -20000),  # -100 * 200 = -20000
        (100, -200, 0, -20000),  # 100 * -200 = -20000
        (-100, -200, 0, 20000),  # -100 * -200 = 20000
        (100, 200, 1000, 21000),  # with initial acc
        (0, 0, 0, 0),  # zero
        (32767, 32767, 0, 1073676449),  # max values (saturates in 48-bit)
    ]

    print("=== MAC Test Cases ===")
    for a, b, init_acc, expected in test_cases:
        result = init_acc + (a * b)
        print(
            f"a={a:6d} b={b:6d} init={init_acc:12d} -> result={result:12d} (expected={expected:12d})"
        )

    return test_cases


def test_mac_with_clear():
    """Test MAC with clear signal (reset acc to 0)"""

    print("\n=== MAC with Clear ===")
    # Sequence: clr, then accumulate
    acc = 0
    ops = [
        (True, False, 0, 0),  # clr
        (False, True, 10, 10),  # 10*1
        (False, True, 20, 30),  # 10*1 + 20*1
        (False, True, 30, 60),  # 10*1 + 20*1 + 30*1
    ]

    for clr, en, a, expected in ops:
        if clr:
            acc = 0
        elif en:
            acc = acc + a
        print(f"clr={clr} en={en} a={a} -> acc={acc} (expected={expected})")


def generate_mac_test_vectors(num_tests=10):
    """Generate random test vectors for MAC testing"""

    print("\n=== Random MAC Test Vectors ===")
    random.seed(42)

    vectors = []
    for i in range(num_tests):
        a = random.randint(-1000, 1000)
        b = random.randint(-1000, 1000)
        init = random.randint(-5000, 5000)
        expected = init + (a * b)
        vectors.append((a, b, init, expected))

    return vectors


def write_hex_file(filename, values, width=16):
    """Write values to hex file (16-bit format)"""
    with open(filename, "w") as f:
        for v in values:
            # Convert to unsigned 16-bit
            v_unsigned = v & ((1 << width) - 1)
            f.write(f"{v_unsigned:04x}\n")
    print(f"Wrote {len(values)} values to {filename}")


def write_hex_file_32bit(filename, values):
    """Write values to hex file (32-bit format)"""
    with open(filename, "w") as f:
        for v in values:
            v_unsigned = v & 0xFFFFFFFF
            f.write(f"{v_unsigned:08x}\n")
    print(f"Wrote {len(values)} 32-bit values to {filename}")


if __name__ == "__main__":
    # Run tests
    test_mac()
    test_mac_with_clear()
    vectors = generate_mac_test_vectors(20)

    # Extract values for hex files
    a_vals = [v[0] for v in vectors]
    b_vals = [v[1] for v in vectors]
    init_vals = [v[2] for v in vectors]

    write_hex_file("tb/test_mac/a_values.hex", a_vals)
    write_hex_file("tb/test_mac/b_values.hex", b_vals)
    write_hex_file_32bit("tb/test_mac/init_acc.hex", init_vals)

    print("\nMAC test vectors generated!")
