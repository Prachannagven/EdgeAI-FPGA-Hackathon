# ===========================================================================
# spi_top.xdc — Pin constraints for system_top_spi on ZedBoard (xc7z020)
# ===========================================================================
# 6 pins total:
#   clk      → Y9   (100 MHz GCLK from on-board oscillator)
#   rst_n    → T18  (BTNC active-low push button)
#   spi_sclk → AB7  (Pmod JC1_P)
#   spi_mosi → AB6  (Pmod JC1_N)
#   spi_miso → AA4  (Pmod JC2_P)
#   spi_cs_n → Y4   (Pmod JC2_N)
# ===========================================================================

# ── System clock (100 MHz) ────────────────────────────────────────────
set_property PACKAGE_PIN Y9 [get_ports clk]
set_property IOSTANDARD LVCMOS33 [get_ports clk]
create_clock -name sys_clk -period 10.000 [get_ports clk]

# ── Reset (active-low, BTNC) ─────────────────────────────────────────
set_property PACKAGE_PIN T18 [get_ports rst_n]
set_property IOSTANDARD LVCMOS18 [get_ports rst_n]

# ── SPI interface on Pmod JC (pairs 1 & 2, LVCMOS33 = 3.3V, matches RPi) ──
set_property PACKAGE_PIN AB7 [get_ports spi_sclk]
set_property PACKAGE_PIN AB6 [get_ports spi_mosi]
set_property PACKAGE_PIN AA4 [get_ports spi_miso]
set_property PACKAGE_PIN Y4  [get_ports spi_cs_n]

set_property IOSTANDARD LVCMOS33 [get_ports spi_sclk]
set_property IOSTANDARD LVCMOS33 [get_ports spi_mosi]
set_property IOSTANDARD LVCMOS33 [get_ports spi_miso]
set_property IOSTANDARD LVCMOS33 [get_ports spi_cs_n]

# SPI inputs are asynchronous — tell Vivado not to time them
set_input_delay  -clock sys_clk -max 5.0 [get_ports {spi_sclk spi_mosi spi_cs_n}]
set_input_delay  -clock sys_clk -min 0.0 [get_ports {spi_sclk spi_mosi spi_cs_n}]
set_output_delay -clock sys_clk -max 5.0 [get_ports spi_miso]
set_output_delay -clock sys_clk -min 0.0 [get_ports spi_miso]
set_false_path -from [get_ports {spi_sclk spi_mosi spi_cs_n}]
set_false_path -to   [get_ports spi_miso]
