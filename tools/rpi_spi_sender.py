#!/usr/bin/env python3
"""
RPi SPI sender for EdgeAI FPGA inference.

Sends 64-bit data words to the FPGA over SPI and reads back predictions.

Wiring (RPi → ZedBoard Pmod JC):
    GPIO 11 (SPI0_SCLK) → JC1_P (AB7)
    GPIO 10 (SPI0_MOSI) → JC1_N (AB6)
    GPIO  9 (SPI0_MISO) → JC2_P (AA4)
    GPIO  8 (SPI0_CE0)  → JC2_N (Y4)
    GND                  → JC GND

Enable SPI on the RPi:
    sudo raspi-config  →  Interface Options  →  SPI  →  Enable
    (or add 'dtparam=spi=on' to /boot/config.txt and reboot)

Install:
    pip install spidev

Usage:
    python rpi_spi_sender.py --demo          # send a few test words
    python rpi_spi_sender.py --word 0x0101010101000FA0
    python rpi_spi_sender.py --csv data.csv --col Global_active_power --scale 1000
"""

from __future__ import annotations

import argparse
import struct
import sys
import time


def open_spi(
    bus: int = 0, device: int = 0, speed_hz: int = 1_000_000
) -> "spidev.SpiDev":
    import spidev  # type: ignore

    spi = spidev.SpiDev()
    spi.open(bus, device)
    spi.max_speed_hz = speed_hz
    spi.mode = 0b00  # SPI Mode 0: CPOL=0, CPHA=0
    return spi


def build_word(
    sample_int16: int,
    month: int = 1,
    day: int = 1,
    hour: int = 0,
    minute: int = 0,
    dow: int = 0,
    week: int = 1,
) -> int:
    """Pack timestamp + sample into 64-bit word matching stream_proto_ctrl format.

    Format: {month[8], day[8], hour[8], minute[8], dow[8], week[8], sample[16]}
    """
    sample_u16 = sample_int16 & 0xFFFF
    return (
        (month & 0xFF) << 56
        | (day & 0xFF) << 48
        | (hour & 0xFF) << 40
        | (minute & 0xFF) << 32
        | (dow & 0xFF) << 24
        | (week & 0xFF) << 16
        | sample_u16
    )


def send_word(spi: "spidev.SpiDev", word: int) -> bytes:
    """Send a 64-bit word and return the 21-byte MISO response.

    First 8 bytes sent = the data word (MSB first).
    Extra 13 bytes of 0x00 to clock out the full prediction response.
    MISO returns: [status, pred_stream[13:0], pred_timestamp[5:0]]
    """
    tx = list(word.to_bytes(8, "big")) + [0x00] * 13  # 21 bytes total
    rx = spi.xfer2(tx)
    return bytes(rx)


def parse_response(rx: bytes) -> dict:
    """Parse 21-byte MISO response into prediction fields."""
    has_pred = bool(rx[0] & 0x80)
    # pred_stream: bytes 1..14 = 112 bits, 7 × INT16 (MSB first)
    preds = []
    for i in range(7):
        raw = int.from_bytes(rx[1 + 2 * i : 3 + 2 * i], "big", signed=False)
        # Convert to signed INT16
        if raw >= 0x8000:
            raw -= 0x10000
        preds.append(raw)
    # pred_timestamp: bytes 15..20 = 48 bits
    ts_bytes = rx[15:21]
    ts_month = ts_bytes[0]
    ts_day = ts_bytes[1]
    ts_hour = ts_bytes[2]
    ts_minute = ts_bytes[3]
    ts_dow = ts_bytes[4]
    ts_week = ts_bytes[5]

    return {
        "has_prediction": has_pred,
        "predictions": preds,
        "timestamp": {
            "month": ts_month,
            "day": ts_day,
            "hour": ts_hour,
            "minute": ts_minute,
            "dow": ts_dow,
            "week": ts_week,
        },
    }


def demo_mode(spi: "spidev.SpiDev") -> None:
    """Send a handful of test words and print responses."""
    print("Sending 3 test words...")
    for i in range(3):
        word = build_word(sample_int16=1000 * (i + 1), hour=i)
        rx = send_word(spi, word)
        resp = parse_response(rx)
        print(f"  Word {i}: 0x{word:016X}  →  {resp}")
        time.sleep(0.1)


def csv_mode(
    spi: "spidev.SpiDev",
    csv_path: str,
    column: str,
    scale: float,
    max_rows: int,
    delay: float,
) -> None:
    """Stream samples from a CSV file."""
    import csv as csvlib

    with open(csv_path) as f:
        reader = csvlib.DictReader(f)
        for row_idx, row in enumerate(reader):
            if row_idx >= max_rows:
                break
            raw_val = float(row[column])
            sample = int(round(raw_val * scale))
            sample = max(-32768, min(32767, sample))
            word = build_word(sample_int16=sample)
            rx = send_word(spi, word)
            resp = parse_response(rx)
            if resp["has_prediction"]:
                preds = resp["predictions"]
                print(f"[{row_idx:5d}] sample={sample:6d}  pred={preds}")
            elif row_idx % 10 == 0:
                print(f"[{row_idx:5d}] sample={sample:6d}  (filling window...)")
            time.sleep(delay)


def main() -> None:
    p = argparse.ArgumentParser(description="RPi SPI sender for EdgeAI FPGA")
    p.add_argument("--bus", type=int, default=0, help="SPI bus (default 0)")
    p.add_argument("--device", type=int, default=0, help="SPI device/CE (default 0)")
    p.add_argument(
        "--speed", type=int, default=1_000_000, help="SPI clock Hz (default 1 MHz)"
    )
    p.add_argument("--demo", action="store_true", help="Send test words")
    p.add_argument(
        "--word", type=str, help="Send a single 64-bit hex word (e.g. 0x...)"
    )
    p.add_argument("--csv", type=str, help="CSV file to stream from")
    p.add_argument(
        "--col", type=str, default="Global_active_power", help="CSV column name"
    )
    p.add_argument(
        "--scale", type=float, default=1000.0, help="Multiply CSV value before INT16"
    )
    p.add_argument("--max-rows", type=int, default=200, help="Max rows to stream")
    p.add_argument(
        "--delay", type=float, default=0.01, help="Delay between samples (s)"
    )
    args = p.parse_args()

    spi = open_spi(args.bus, args.device, args.speed)

    try:
        if args.demo:
            demo_mode(spi)
        elif args.word:
            word = int(args.word, 0)
            rx = send_word(spi, word)
            resp = parse_response(rx)
            print(f"Sent: 0x{word:016X}")
            print(f"Response: {resp}")
        elif args.csv:
            csv_mode(spi, args.csv, args.col, args.scale, args.max_rows, args.delay)
        else:
            p.print_help()
    finally:
        spi.close()


if __name__ == "__main__":
    main()
