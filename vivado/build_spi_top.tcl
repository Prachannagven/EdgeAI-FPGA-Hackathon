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
set project_name "edgeai_spi_top"
# SPI hardware build: top = system_top_spi, Pi-facing 4-wire SPI plus
# board-local clk/rst, with canonical stream_eval artifacts for internal mems.
set weights_dir  [file normalize [file join $repo_dir weights quantized_weights golden stream_eval]]
set out_dir      [file normalize [file join $repo_dir vivado out_spi]]
set jobs         6
set use_banked_tcn_weight_mem 1
set n_par        8

if {$argc >= 1} { set part         [lindex $argv 0] }
if {$argc >= 2} { set project_name [lindex $argv 1] }
if {$argc >= 3} { set weights_dir  [resolve_repo_path $repo_dir [lindex $argv 2]] }
if {$argc >= 4} { set out_dir      [resolve_repo_path $repo_dir [lindex $argv 3]] }
if {$argc >= 5} { set jobs         [lindex $argv 4] }
if {$argc >= 6} { set use_banked_tcn_weight_mem [lindex $argv 5] }
if {$argc >= 7} { set n_par        [lindex $argv 6] }

set prj_dir [file join $repo_dir vivado project_spi $project_name]
file mkdir $prj_dir
file mkdir $out_dir

puts "INFO: repo_dir=$repo_dir"
puts "INFO: project_name=$project_name"
puts "INFO: part=$part"
puts "INFO: weights_dir=$weights_dir"
puts "INFO: out_dir=$out_dir"
puts "INFO: jobs=$jobs"
puts "INFO: use_banked_tcn_weight_mem=$use_banked_tcn_weight_mem"
puts "INFO: n_par=$n_par"

if {![file exists [file join $weights_dir b0_c1_w.hex]]} {
    puts "ERROR: Missing weights in $weights_dir"
    puts "ERROR: Expected [file join $weights_dir b0_c1_w.hex]"
    exit 2
}

if {$use_banked_tcn_weight_mem} {
    set required_banked_roots [list \
        b0_c1_w.hex \
        b0_c2_w.hex \
        b0_sk_w.hex \
        b1_c1_w.hex \
        b1_c2_w.hex \
        b2_c1_w.hex \
        b2_c2_w.hex \
    ]

    for {set bank 0} {$bank < $n_par} {incr bank} {
        foreach root $required_banked_roots {
            set abs_f [file join $weights_dir "${root}.b${bank}"]
            if {![file exists $abs_f]} {
                puts "ERROR: Missing banked TCN weight file: $abs_f"
                puts "ERROR: build_spi_top.tcl was invoked with USE_BANKED_TCN_WEIGHT_MEM=1"
                puts "ERROR: Expected one file per bank for N_PAR=$n_par"
                puts "ERROR: Regenerate stream_eval artifacts with:"
                puts "ERROR:   python tb/golden/gen_stream_eval_vectors.py"
                puts "ERROR:   python tb/golden/gen_banked_hex.py"
                exit 2
            }
        }
    }
}

create_project -force $project_name $prj_dir -part $part
set_property target_language Verilog [current_project]

# Use a stronger implementation recipe now that synthesis timing is clean
# and only a small routed slack remains.
set_property strategy Flow_PerfOptimized_high [get_runs synth_1]
set_property strategy Performance_ExplorePostRoutePhysOpt [get_runs impl_1]
set_property STEPS.OPT_DESIGN.ARGS.DIRECTIVE ExploreWithRemap [get_runs impl_1]
set_property STEPS.PLACE_DESIGN.ARGS.DIRECTIVE Explore [get_runs impl_1]
set_property STEPS.PHYS_OPT_DESIGN.IS_ENABLED true [get_runs impl_1]
set_property STEPS.PHYS_OPT_DESIGN.ARGS.DIRECTIVE AggressiveExplore [get_runs impl_1]
set_property STEPS.ROUTE_DESIGN.ARGS.DIRECTIVE Explore [get_runs impl_1]
set_property STEPS.POST_ROUTE_PHYS_OPT_DESIGN.IS_ENABLED true [get_runs impl_1]
set_property STEPS.POST_ROUTE_PHYS_OPT_DESIGN.ARGS.DIRECTIVE AggressiveExplore [get_runs impl_1]

set rtl_list [list \
    rtl_final/pkg/nn_pkg.sv \
    rtl_final/primitives/mac.sv \
    rtl_final/primitives/mac_array.sv \
    rtl_final/primitives/spi_slave.sv \
    rtl_final/blocks/avg_pool.sv \
    rtl_final/blocks/linear_layer.sv \
    rtl_final/neural/temporal_block_fast.sv \
    rtl_final/neural/temporal_block_rt.sv \
    rtl_final/neural/tcn_backbone_shared.sv \
    rtl_final/neural/fnn_head.sv \
    rtl_final/features/aug_feature_concat.sv \
    rtl_final/features/aug_feature_compute.sv \
    rtl_final/top/inference_top.sv \
    rtl_final/top/stream_proto_ctrl.sv \
    rtl_final/top/system_top_stream.sv \
    rtl_final/top/system_top_stream_pl.sv \
    rtl_final/top/system_top_spi.sv \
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
add_files -fileset constrs_1 [file join $repo_dir vivado spi_top.xdc]

set_property top system_top_spi [current_fileset]
set generic_str "N_PAR=${n_par} USE_INTERNAL_WEIGHT_MEM=1 USE_BANKED_TCN_WEIGHT_MEM=${use_banked_tcn_weight_mem} WEIGHT_HEX_DIR=${weights_dir}/ TCN_BANK_HEX_DIR=${weights_dir}/"
set_property generic $generic_str [current_fileset]

update_compile_order -fileset sources_1

launch_runs synth_1 -jobs $jobs
wait_on_run synth_1

open_run synth_1
report_utilization -file [file join $out_dir synth_utilization.rpt]
report_timing_summary -delay_type max -max_paths 20 -report_unconstrained -file [file join $out_dir synth_timing_summary.rpt]

launch_runs impl_1 -to_step write_bitstream -jobs $jobs
wait_on_run impl_1

open_run impl_1
report_utilization -file [file join $out_dir impl_utilization.rpt]
report_timing_summary -delay_type max -max_paths 20 -report_unconstrained -file [file join $out_dir impl_timing_summary.rpt]
report_design_analysis -congestion -file [file join $out_dir impl_congestion.rpt]

set impl_wns [get_property STATS.WNS [get_runs impl_1]]
set impl_tns [get_property STATS.TNS [get_runs impl_1]]
set synth_wns [get_property STATS.WNS [get_runs synth_1]]
set synth_tns [get_property STATS.TNS [get_runs synth_1]]

set bit_file [file join $out_dir ${project_name}.bit]
file copy -force [get_property BITSTREAM.FILE [get_runs impl_1]] $bit_file
puts "INFO: Bitstream written to $bit_file"

set summary_file [open [file join $out_dir summary.txt] w]
puts $summary_file "part=$part"
puts $summary_file "project=$project_name"
puts $summary_file "weights_dir=$weights_dir"
puts $summary_file "synth_wns=$synth_wns"
puts $summary_file "synth_tns=$synth_tns"
puts $summary_file "impl_wns=$impl_wns"
puts $summary_file "impl_tns=$impl_tns"
puts $summary_file "bitstream=$bit_file"
close $summary_file

puts "RESULT: synth_wns=$synth_wns synth_tns=$synth_tns"
puts "RESULT: impl_wns=$impl_wns impl_tns=$impl_tns"
puts "RESULT: bitstream=$bit_file"
puts "RESULT: reports_dir=$out_dir"

exit 0
