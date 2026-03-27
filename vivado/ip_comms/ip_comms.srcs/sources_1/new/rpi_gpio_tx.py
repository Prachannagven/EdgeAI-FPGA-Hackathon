#!/usr/bin/env python3

import argparse
import time
from typing import Iterable, List

import RPi.GPIO as GPIO

# =============================
# Reconfigurable GPIO pin defines (BCM numbering)
# =============================
CLK_PIN = 17
DVALID_PIN = 27
READY_PIN = 22

DATA_PIN_0 = 5
DATA_PIN_1 = 6
DATA_PIN_2 = 13
DATA_PIN_3 = 19
DATA_PIN_4 = 26
DATA_PIN_5 = 16
DATA_PIN_6 = 20
DATA_PIN_7 = 21
DATA_PIN_8 = 12
DATA_PIN_9 = 25
DATA_PIN_10 = 24
DATA_PIN_11 = 23
DATA_PIN_12 = 18
DATA_PIN_13 = 15

DATA_PINS: List[int] = [
    DATA_PIN_0,
    DATA_PIN_1,
    DATA_PIN_2,
    DATA_PIN_3,
    DATA_PIN_4,
    DATA_PIN_5,
    DATA_PIN_6,
    DATA_PIN_7,
    DATA_PIN_8,
    DATA_PIN_9,
    DATA_PIN_10,
    DATA_PIN_11,
    DATA_PIN_12,
    DATA_PIN_13,
]

# Timing defines
SETUP_DELAY_S = 0.000001
CLK_HIGH_S = 0.000001
CLK_LOW_S = 0.000001
READY_TIMEOUT_S = 0.1


def init_gpio() -> None:
    GPIO.setwarnings(False)
    GPIO.setmode(GPIO.BCM)

    GPIO.setup(CLK_PIN, GPIO.OUT, initial=GPIO.LOW)
    GPIO.setup(DVALID_PIN, GPIO.OUT, initial=GPIO.LOW)

    for pin in DATA_PINS:
        GPIO.setup(pin, GPIO.OUT, initial=GPIO.LOW)

    GPIO.setup(READY_PIN, GPIO.IN)


def set_data_bus(value_14b: int) -> None:
    for bit in range(14):
        GPIO.output(DATA_PINS[bit], (value_14b >> bit) & 0x1)


def wait_ready(timeout_s: float = READY_TIMEOUT_S) -> bool:
    start = time.monotonic()
    while GPIO.input(READY_PIN) == GPIO.LOW:
        if time.monotonic() - start >= timeout_s:
            return False
    return True


def pulse_clock() -> None:
    GPIO.output(CLK_PIN, GPIO.HIGH)
    time.sleep(CLK_HIGH_S)
    GPIO.output(CLK_PIN, GPIO.LOW)
    time.sleep(CLK_LOW_S)


def send_14b_packet(packet_14b: int, use_ready: bool = True) -> None:
    if packet_14b < 0 or packet_14b > 0x3FFF:
        raise ValueError(f"14-bit packet out of range: {packet_14b}")

    if use_ready and not wait_ready():
        raise TimeoutError("FPGA o_ready stayed LOW beyond timeout")

    set_data_bus(packet_14b)
    GPIO.output(DVALID_PIN, GPIO.HIGH)
    time.sleep(SETUP_DELAY_S)
    pulse_clock()
    GPIO.output(DVALID_PIN, GPIO.LOW)


def split_64b_to_14b_packets(word_64b: int) -> List[int]:
    if word_64b < 0 or word_64b > 0xFFFFFFFFFFFFFFFF:
        raise ValueError(f"64-bit word out of range: {word_64b}")

    p0 = (word_64b >> 50) & 0x3FFF
    p1 = (word_64b >> 36) & 0x3FFF
    p2 = (word_64b >> 22) & 0x3FFF
    p3 = (word_64b >> 8) & 0x3FFF
    p4 = ((word_64b & 0xFF) << 6) & 0x3FFF

    return [p0, p1, p2, p3, p4]


def send_64b_word(word_64b: int, use_ready: bool = True) -> None:
    packets = split_64b_to_14b_packets(word_64b)
    for packet in packets:
        send_14b_packet(packet, use_ready=use_ready)


def send_words(words: Iterable[int], use_ready: bool = True) -> None:
    for word in words:
        send_64b_word(word, use_ready=use_ready)


def parse_words(values: List[str]) -> List[int]:
    parsed: List[int] = []
    for token in values:
        parsed.append(int(token, 0))
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Transmit 64-bit words from Raspberry Pi GPIO using 14-bit + d_valid + clock protocol"
    )
    parser.add_argument(
        "words",
        nargs="+",
        help="64-bit words to transmit (supports 0x.. hex or decimal)",
    )
    parser.add_argument(
        "--ignore-ready",
        action="store_true",
        help="Transmit without waiting for READY_PIN",
    )

    args = parser.parse_args()
    words = parse_words(args.words)

    init_gpio()
    try:
        send_words(words, use_ready=not args.ignore_ready)
    finally:
        GPIO.cleanup()


if __name__ == "__main__":
    main()
