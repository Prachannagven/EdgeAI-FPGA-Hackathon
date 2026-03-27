# ============================================================================
# build_zed_system.tcl - Build ZedBoard bitstream + export XSA
# ============================================================================
# Usage:
#   vivado -mode batch -source vivado/build_zed_system.tcl \
#     -tclargs [part] [project_name] [weights_hex_dir] [out_dir]
#
# Example:
#   vivado -mode batch -source vivado/build_zed_system.tcl \
#     -tclargs xc7z020clg484-1 edgeai_zed tb/golden/tb_vectors/system_0000 vivado/out
#
# Notes:
# - Uses IP Integrator with processing_system7 + module-ref system_top_ps_pl.
# - Configures PS to expose M_AXI_GP0 and FCLK0 to PL.
# - Attempts board automation for ZedBoard if board files are installed.
# ============================================================================

set script_dir [file dirname [file normalize [info script]]]
set repo_dir   [file normalize [file join $script_dir ..]]

proc resolve_repo_path {repo_dir p} {
    if {$p eq ""} {
        return $p
    }
    if {[string match "~*" $p]} {
        return [file normalize $p]
    }
    if {[file pathtype $p] eq "absolute"} {
        return [file normalize $p]
    }
    return [file normalize [file join $repo_dir $p]]
}

set part         "xc7z020clg484-1"
set project_name "edgeai_zed"
set weights_dir  [file normalize [file join $repo_dir tb golden tb_vectors system_0000]]
set out_dir      [file normalize [file join $repo_dir vivado out]]

if {$argc >= 1} { set part         [lindex $argv 0] }
if {$argc >= 2} { set project_name [lindex $argv 1] }
if {$argc >= 3} { set weights_dir  [resolve_repo_path $repo_dir [lindex $argv 2]] }
if {$argc >= 4} { set out_dir      [resolve_repo_path $repo_dir [lindex $argv 3]] }

set prj_dir    [file join $repo_dir vivado project $project_name]
set bank_dir   [file join $prj_dir weight_banks]
set n_par      8

file mkdir $out_dir
file mkdir $prj_dir

proc emit_banked_weight_hex {src_dir dst_dir file_name taps n_par} {
    set src_path [file join $src_dir $file_name]
    set src_fh [open $src_path r]
    set words {}
    while {[gets $src_fh line] >= 0} {
        set line [string trim $line]
        if {$line eq ""} {
            continue
        }
        lappend words $line
    }
    close $src_fh

    set count [llength $words]
    if {$count % $n_par != 0} {
        error "Weight file $src_path has $count entries, not divisible by N_PAR=$n_par"
    }

    set bank_depth [expr {$count / $n_par}]
    for {set lane 0} {$lane < $n_par} {incr lane} {
        set out_path [file join $dst_dir "${file_name}.b${lane}"]
        set out_fh [open $out_path w]
        for {set addr 0} {$addr < $bank_depth} {incr addr} {
            set grp [expr {$addr / $taps}]
            set tap [expr {$addr % $taps}]
            set flat_idx [expr {(($grp * $n_par + $lane) * $taps) + $tap}]
            puts $out_fh [lindex $words $flat_idx]
        }
        close $out_fh
    }
}

puts "INFO: repo_dir=$repo_dir"
puts "INFO: project=$project_name"
puts "INFO: part=$part"
puts "INFO: weights_dir=$weights_dir"
puts "INFO: out_dir=$out_dir"

if {![file exists [file join $weights_dir b0_c1_w.hex]]} {
    puts "ERROR: Expected weight hex file not found in $weights_dir"
    puts "ERROR: Missing file: [file join $weights_dir b0_c1_w.hex]"
    exit 2
}

file delete -force $bank_dir
file mkdir $bank_dir
emit_banked_weight_hex $weights_dir $bank_dir b0_c1_w.hex 3 $n_par
emit_banked_weight_hex $weights_dir $bank_dir b0_c2_w.hex 192 $n_par
emit_banked_weight_hex $weights_dir $bank_dir b0_sk_w.hex 1 $n_par
emit_banked_weight_hex $weights_dir $bank_dir b1_c1_w.hex 192 $n_par
emit_banked_weight_hex $weights_dir $bank_dir b1_c2_w.hex 192 $n_par
emit_banked_weight_hex $weights_dir $bank_dir b2_c1_w.hex 192 $n_par
emit_banked_weight_hex $weights_dir $bank_dir b2_c2_w.hex 192 $n_par

create_project -force $project_name $prj_dir -part $part
set_property target_language Verilog [current_project]

# Optional board part (if board repo installed)
set zed_parts [get_board_parts -quiet *zedboard*]
if {[llength $zed_parts] > 0} {
    set bp [lindex $zed_parts 0]
    puts "INFO: Using board_part=$bp"
    set_property board_part $bp [current_project]
} else {
    puts "INFO: ZedBoard board_part not found; continuing with part-only flow"
}

# Add RTL (non-testbench) sources.
set rtl_list [list \
    rtl/pkg/nn_pkg.sv \
    rtl/primitives/mac.sv \
    rtl/primitives/mac_array.sv \
    rtl/primitives/relu.sv \
    rtl/primitives/div_by_const.sv \
    rtl/blocks/avg_pool.sv \
    rtl/blocks/linear_layer.sv \
    rtl/neural/temporal_block_fast.sv \
    rtl/neural/temporal_block_rt.sv \
    rtl/neural/tcn_backbone_shared.sv \
    rtl/neural/fnn_head.sv \
    rtl/features/aug_feature_concat.sv \
    rtl/features/aug_feature_compute.sv \
    rtl/top/inference_top.sv \
    rtl/top/axi_lite_ctrl.sv \
    rtl/top/system_top.sv \
    rtl/top/system_top_ps_pl.sv \
]

set abs_rtl {}
foreach f $rtl_list {
    set abs_f [file join $repo_dir $f]
    if {![file exists $abs_f]} {
        puts "ERROR: Missing RTL source file: $abs_f"
        exit 2
    }
    lappend abs_rtl $abs_f
}
add_files -norecurse $abs_rtl
update_compile_order -fileset sources_1
set_property top system_top_ps_pl [current_fileset]

# Package system_top_ps_pl as a local custom IP (Vivado 2019.2-friendly).
set ip_repo_dir [file join $prj_dir ip_repo]
set ip_root_dir [file join $ip_repo_dir system_top_ps_pl_1_0]
file mkdir $ip_repo_dir
file delete -force $ip_root_dir

ipx::package_project -root_dir $ip_root_dir \
    -vendor user.org -library user -taxonomy /UserIP \
    -import_files -force

set core [ipx::current_core]
set_property name system_top_ps_pl $core
set_property version 1.0 $core
ipx::save_core $core
ipx::unload_core $core

set_property ip_repo_paths $ip_repo_dir [current_project]
update_ip_catalog

# Create block design
create_bd_design "design_1"

create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 processing_system7_0

# Apply PS automation. Use board preset when available.
if {[llength $zed_parts] > 0} {
    apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \
        -config {apply_board_preset "1" make_external "FIXED_IO, DDR" Master "Disable" Slave "Disable"} \
        [get_bd_cells processing_system7_0]
} else {
    apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \
        -config {apply_board_preset "0" make_external "FIXED_IO, DDR" Master "Disable" Slave "Disable"} \
        [get_bd_cells processing_system7_0]
}

# Force-enable PS UART1 so Vitis BSP exposes xuartps (USB-UART on ZedBoard).
# On boards without preset support, lock UART1 to MIO 48..49.
if {[catch {
    set_property -dict [list \
        CONFIG.PCW_UART1_PERIPHERAL_ENABLE {1} \
        CONFIG.PCW_UART1_GRP_FULL_ENABLE {1} \
        CONFIG.PCW_UART1_UART1_IO {MIO 48 .. 49} \
        CONFIG.PCW_UART1_GRP_FULL_IO {MIO 48 .. 49} \
    ] [get_bd_cells processing_system7_0]
} uart_cfg_err]} {
    puts "WARN: UART1 MIO pin assignment failed ($uart_cfg_err); enabling UART1 without fixed MIO."
    set_property -dict [list \
        CONFIG.PCW_UART1_PERIPHERAL_ENABLE {1} \
    ] [get_bd_cells processing_system7_0]
}

# Add custom-IP PL subsystem
create_bd_cell -type ip -vlnv user.org:user:system_top_ps_pl:1.0 system_top_ps_pl_0

# Set module parameters for internal weight preload
set_property -dict [list \
    CONFIG.AXI_ADDR_W {12} \
    CONFIG.N_PAR {8} \
    CONFIG.USE_INTERNAL_WEIGHT_MEM {1} \
    CONFIG.WEIGHT_HEX_DIR "${weights_dir}/" \
    CONFIG.USE_BANKED_TCN_WEIGHT_MEM {1} \
    CONFIG.TCN_BANK_HEX_DIR "${bank_dir}/" \
] [get_bd_cells system_top_ps_pl_0]

# Clock/reset from PS to PL logic
connect_bd_net [get_bd_pins processing_system7_0/FCLK_CLK0]   [get_bd_pins system_top_ps_pl_0/clk]
connect_bd_net [get_bd_pins processing_system7_0/FCLK_RESET0_N] [get_bd_pins system_top_ps_pl_0/rst_n]

# AXI automation: PS master -> PL AXI4-Lite slave (inserts required converter/interconnect)
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config {Master "/processing_system7_0/M_AXI_GP0" Clk "/processing_system7_0/FCLK_CLK0"} \
    [get_bd_intf_pins system_top_ps_pl_0/S_AXI]

validate_bd_design
save_bd_design

# Generate HDL wrapper and set top
make_wrapper -files [get_files design_1.bd] -top
add_files -norecurse [file join $prj_dir $project_name.srcs sources_1 bd design_1 hdl design_1_wrapper.v]
set_property top design_1_wrapper [current_fileset]
update_compile_order -fileset sources_1

# Run synthesis + implementation + bitstream
launch_runs synth_1 -jobs 8
wait_on_run synth_1
launch_runs impl_1 -to_step write_bitstream -jobs 8
wait_on_run impl_1

open_run impl_1

# Export artifacts
set bit_path [file join $out_dir ${project_name}.bit]
set xsa_path [file join $out_dir ${project_name}.xsa]

write_bitstream -force $bit_path
write_hw_platform -fixed -include_bit -force -file $xsa_path

puts "INFO: Build complete"
puts "INFO: bitstream: $bit_path"
puts "INFO: xsa:       $xsa_path"

exit 0
