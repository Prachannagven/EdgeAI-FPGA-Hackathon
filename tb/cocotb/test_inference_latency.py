from __future__ import annotations

from datetime import datetime, timedelta

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge


SYS_CLK_NS = 10
T_LEN = 64


def clip_i16(value: int) -> int:
    return max(-32768, min(32767, int(value)))


def make_timestamp_48(dt: datetime) -> int:
    return (
        (dt.month & 0xFF) << 40
        | (dt.day & 0xFF) << 32
        | (dt.hour & 0xFF) << 24
        | (dt.minute & 0xFF) << 16
        | (dt.weekday() & 0xFF) << 8
        | (dt.isocalendar()[1] & 0xFF)
    )


def pack_word(timestamp_48: int, sample_i16: int) -> int:
    return ((timestamp_48 & 0xFFFF_FFFF_FFFF) << 16) | (sample_i16 & 0xFFFF)


async def wait_for_high(signal, clk, timeout_cycles: int, label: str) -> int:
    for cycle_offset in range(1, timeout_cycles + 1):
        await RisingEdge(clk)
        if int(signal.value) == 1:
            return cycle_offset
    raise AssertionError(f"Timed out waiting for {label} after {timeout_cycles} cycles")


@cocotb.test()
async def test_inference_latency_no_spi(dut):
    """Measure non-SPI latency through system_top_stream_pl.

    Reported values:
      - last_input -> trigger: stream-control overhead before inference starts
      - trigger -> feat_done: aug-feature compute latency
      - trigger -> core_y_valid: inference core latency after trigger
      - trigger -> start: full non-SPI latency from inference trigger to packed output
      - last_input -> start: total non-SPI top-level latency after the 64th sample arrives
    """

    cocotb.start_soon(Clock(dut.clk, SYS_CLK_NS, unit="ns").start())

    dut.rst_n.value = 0
    dut.in_valid.value = 0
    dut.in_data.value = 0
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    for _ in range(5):
        await RisingEdge(dut.clk)

    base_dt = datetime(2007, 1, 1, 0, 0)

    for sample_idx in range(T_LEN):
        sample = clip_i16((sample_idx - (T_LEN // 2)) * 37)
        timestamp = make_timestamp_48(base_dt + timedelta(minutes=sample_idx))
        dut.in_data.value = pack_word(timestamp, sample)
        dut.in_valid.value = 1
        await RisingEdge(dut.clk)

    dut.in_valid.value = 0
    dut.in_data.value = 0

    trigger_offset = await wait_for_high(
        dut.u_system_top_stream.trigger,
        dut.clk,
        timeout_cycles=2000,
        label="trigger",
    )

    feat_done_offset = trigger_offset + await wait_for_high(
        dut.u_system_top_stream.feat_done,
        dut.clk,
        timeout_cycles=2000,
        label="feat_done",
    )

    core_y_valid_offset = trigger_offset + await wait_for_high(
        dut.u_system_top_stream.u_inf.y_valid,
        dut.clk,
        timeout_cycles=800000,
        label="u_inf.y_valid",
    )

    start_offset = core_y_valid_offset
    if int(dut.start.value) != 1:
        start_offset = core_y_valid_offset + await wait_for_high(
            dut.start,
            dut.clk,
            timeout_cycles=16,
            label="start",
        )

    last_input_to_trigger = trigger_offset
    trigger_to_feat_done = feat_done_offset - trigger_offset
    trigger_to_core_y_valid = core_y_valid_offset - trigger_offset
    trigger_to_start = start_offset - trigger_offset
    last_input_to_start = start_offset

    dut._log.info("Latency measurement (SPI excluded):")
    dut._log.info(f"  last_input -> trigger      : {last_input_to_trigger} cycles")
    dut._log.info(f"  trigger -> feat_done       : {trigger_to_feat_done} cycles")
    dut._log.info(f"  trigger -> core_y_valid    : {trigger_to_core_y_valid} cycles")
    dut._log.info(f"  trigger -> start           : {trigger_to_start} cycles")
    dut._log.info(f"  last_input -> start        : {last_input_to_start} cycles")
    dut._log.info(
        f"  core latency @100MHz       : {trigger_to_core_y_valid * SYS_CLK_NS / 1000:.3f} us"
    )
    dut._log.info(
        f"  top latency @100MHz        : {last_input_to_start * SYS_CLK_NS / 1000:.3f} us"
    )

    assert 60 <= last_input_to_trigger <= 80, (
        f"Unexpected last_input->trigger latency: {last_input_to_trigger}"
    )
    assert 180 <= trigger_to_feat_done <= 260, (
        f"Unexpected trigger->feat_done latency: {trigger_to_feat_done}"
    )
    assert trigger_to_core_y_valid > 500000, (
        f"Core latency too small to be credible: {trigger_to_core_y_valid}"
    )
    assert trigger_to_start >= trigger_to_core_y_valid, (
        "Packed-output latency should not precede core y_valid"
    )