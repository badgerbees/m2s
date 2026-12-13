# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

# vivado -mode batch -source scripts/build_kv260_fullchip.tcl -tclargs <EDIF> <work-directory> <report-directory> ?design|build|resume-synth?
if {$argc < 3 || $argc > 4} {
    error "Expected mapped EDIF, a fresh work directory, report directory, and optional design/build phase"
}
lassign $argv edif work reports phase
if {$phase eq ""} { set phase build }
if {$phase ni {design build resume-synth}} { error "Expected design, build, or resume-synth" }
set edif [file normalize $edif]
set work [file normalize $work]
set reports [file normalize $reports]
set repo [file dirname [file dirname [file normalize [info script]]]]
set part xck26-sfvc784-2lv-c
set board xilinx.com:kv260_som:part0:1.4
if {[info exists ::env(M2S_KV260_BOARD_REPO)]} {
    set_param board.repoPaths [list [file normalize $::env(M2S_KV260_BOARD_REPO)]]
}
if {![llength [get_board_parts -quiet $board]]} {
    error "Install KV260 SOM board files 1.4 or set M2S_KV260_BOARD_REPO to their repository"
}
set xpr [file join $work project/m2s_fullchip.xpr]
set core_dcp [file join $work core_netlist.dcp]
if {$phase ne "resume-synth" && [file exists $xpr]} {
    error "Use a fresh work directory to keep prior runs and bitstreams intact"
}
file mkdir $work $reports
set_param general.maxThreads 4

proc add_ip {name instance} {
    set versions [lsort -dictionary [get_ipdefs -quiet xilinx.com:ip:${name}:*]]
    if {![llength $versions]} { error "Missing Vivado IP $name" }
    create_bd_cell -type ip -vlnv [lindex $versions end] $instance
}

if {$phase eq "build"} {
    if {![file isfile $edif]} { error "Mapped shared_5m EDIF missing: $edif" }
    create_project -in_memory -part $part
    read_edif $edif
    link_design -part $part -top m2s_kv260_top -mode out_of_context
    write_checkpoint -force $core_dcp
    close_project
}

if {$phase eq "resume-synth"} {
    if {![file isfile $xpr] || ![file isfile $core_dcp]} {
        error "The saved Vivado project and linked core checkpoint are required"
    }
    open_project $xpr
    open_bd_design [get_files kv260_system.bd]
    set clk_hz [get_property CONFIG.FREQ_HZ [get_bd_pins zynq_ultra_ps_e_0/pl_clk0]]
} else {
    create_project m2s_fullchip [file join $work project] -part $part
    set_property board_part $board [current_project]
    set sources [file join $repo hw/boards/kv260]
    add_files -norecurse [list [file join $sources m2s_kv260_axil.v] [file join $sources m2s_kv260_core_stub.v]]
    update_compile_order -fileset sources_1
    create_bd_design kv260_system
    set ps [add_ip zynq_ultra_ps_e zynq_ultra_ps_e_0]
    apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset "1"} $ps
    set_property -dict [list CONFIG.PSU__USE__M_AXI_GP0 {0} CONFIG.PSU__USE__M_AXI_GP1 {0} CONFIG.PSU__USE__M_AXI_GP2 {1} CONFIG.PSU__MAXIGP2__DATA_WIDTH {32} CONFIG.PSU__FPGA_PL0_ENABLE {1} CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {125}] $ps
    set reset [add_ip proc_sys_reset proc_sys_reset_0]
    set_property -dict [list CONFIG.C_EXT_RESET_HIGH {0} CONFIG.C_AUX_RESET_HIGH {1}] $reset
    set zero [add_ip xlconstant reset_inactive]
    set_property CONFIG.CONST_VAL 0 $zero
    set one [add_ip xlconstant clock_locked]
    set_property CONFIG.CONST_VAL 1 $one
    set slice [add_ip axi_register_slice axi_register_slice_0]
    set_property -dict [list CONFIG.REG_AW {7} CONFIG.REG_W {7} CONFIG.REG_B {7} CONFIG.REG_AR {7} CONFIG.REG_R {7}] $slice
    set converter [add_ip axi_protocol_converter axi_protocol_converter_0]
    set_property -dict [list CONFIG.SI_PROTOCOL {AXI4} CONFIG.MI_PROTOCOL {AXI4LITE}] $converter
    set mmio [create_bd_cell -type module -reference m2s_kv260_axil m2s]

    connect_bd_intf_net [get_bd_intf_pins $ps/M_AXI_HPM0_LPD] [get_bd_intf_pins $slice/S_AXI]
    connect_bd_intf_net [get_bd_intf_pins $slice/M_AXI] [get_bd_intf_pins $converter/S_AXI]
    connect_bd_intf_net [get_bd_intf_pins $converter/M_AXI] [get_bd_intf_pins $mmio/S_AXI]
    connect_bd_net [get_bd_pins $ps/pl_clk0] [get_bd_pins $ps/maxihpm0_lpd_aclk] [get_bd_pins $reset/slowest_sync_clk] [get_bd_pins $slice/aclk] [get_bd_pins $converter/aclk] [get_bd_pins $mmio/clk]
    connect_bd_net [get_bd_pins $ps/pl_resetn0] [get_bd_pins $reset/ext_reset_in]
    connect_bd_net [get_bd_pins $one/dout] [get_bd_pins $reset/dcm_locked]
    connect_bd_net [get_bd_pins $zero/dout] [get_bd_pins $reset/aux_reset_in] [get_bd_pins $reset/mb_debug_sys_rst]
    connect_bd_net [get_bd_pins $reset/peripheral_aresetn] [get_bd_pins $slice/aresetn] [get_bd_pins $converter/aresetn] [get_bd_pins $mmio/rst_n]

    assign_bd_address -offset 0x80000000 -range 64K -target_address_space [get_bd_addr_spaces $ps/Data] [get_bd_addr_segs -of_objects [get_bd_intf_pins $mmio/S_AXI]]
    validate_bd_design
    save_bd_design
    set clk_hz [get_property CONFIG.FREQ_HZ [get_bd_pins $ps/pl_clk0]]
    if {abs($clk_hz - 125000000) > 12500} { error "Expected nominal 125 MHz PL clock, got $clk_hz Hz" }
    set fp [open [file join $reports address_map.tsv] w]
    foreach seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces $ps/Data]] {
        puts $fp "$seg\t[get_property OFFSET $seg]\t[get_property RANGE $seg]"
    }
    close $fp
    write_bd_tcl -force [file join $reports block_design.tcl]
    if {$phase eq "design"} { exit }

    set bd [get_files kv260_system.bd]
    set_property synth_checkpoint_mode None $bd
    generate_target all $bd
    add_files -norecurse [make_wrapper -files $bd -top]
}
set_property top kv260_system_wrapper [get_filesets sources_1]
update_compile_order -fileset sources_1
synth_design -top kv260_system_wrapper -part $part -flatten_hierarchy none
set instance [get_cells -hierarchical -filter {REF_NAME == m2s_kv260_top && IS_BLACKBOX}]
if {[llength $instance] != 1} { error "Expected exactly one M2S core black box" }
read_checkpoint -cell [lindex $instance 0] -strict $core_dcp
if {[llength [get_cells -hierarchical -filter {IS_BLACKBOX}]]} { error "Unresolved black boxes after core linking" }
write_checkpoint -force [file join $work synthesized.dcp]
opt_design
report_utilization -file [file join $reports preplace_utilization.rpt]
place_design -directive AltSpreadLogic_high
write_checkpoint -force [file join $work placed.dcp]
phys_opt_design -directive ExploreWithHoldFix
route_design -directive AggressiveExplore
write_checkpoint -force [file join $work routed.dcp]

report_route_status -file [file join $reports route_status.rpt]
set utilization [report_utilization -return_string]
set fp [open [file join $reports utilization.rpt] w]
puts $fp $utilization
close $fp
report_power -file [file join $reports power.rpt]
report_drc -file [file join $reports drc.rpt]
set timing [report_timing_summary -delay_type min_max -report_unconstrained -return_string]
set fp [open [file join $reports timing_summary.rpt] w]
puts $fp $timing
close $fp
set setup [get_timing_paths -setup -max_paths 1]
set hold [get_timing_paths -hold -max_paths 1]
if {[llength $setup] != 1 || [llength $hold] != 1} { error "Missing full-chip setup or hold paths" }
set fp [open [file join $reports metrics.tsv] w]
puts $fp "wns_ns\t[get_property SLACK $setup]"
puts $fp "whs_ns\t[get_property SLACK $hold]"
puts $fp "clock_hz\t$clk_hz"
puts $fp "power_activity\tvectorless"
if {![regexp -line {^\|\s*CLB LUTs\*?\s*\|\s*([0-9,]+)} $utilization -> sites]} {
    error "Full-chip utilization is missing the CLB LUT count"
}
puts $fp "clb_lut_sites\t[string map {, {}} $sites]"
foreach {key filter} {
    ff {REF_NAME =~ FD*}
    bram36 {REF_NAME == RAMB36E2 || REF_NAME == FIFO36E2}
    bram18 {REF_NAME == RAMB18E2 || REF_NAME == FIFO18E2}
    uram {REF_NAME == URAM288 || REF_NAME == URAM288_BASE}
    dsp {REF_NAME == DSP48E2}
} {
    puts $fp "$key\t[llength [get_cells -quiet -hierarchical -filter $filter]]"
}
close $fp
if {![report_route_status -boolean_check ROUTED_FULLY] ||
    [report_route_status -boolean_check ERRORS_IN_ROUTES] ||
    [get_property SLACK $setup] < 0 || [get_property SLACK $hold] < 0 ||
    ![string match {*All user specified timing constraints are met*} $timing]} {
    error "Full-chip routing or 125 MHz timing did not close. See $reports"
}
foreach check {no_clock unconstrained_internal_endpoints} {
    if {![regexp [format {checking\s+%s\s+\(0\)} $check] $timing]} {
        error "Full-chip timing coverage failed: $check"
    }
}
set bit [file join $work kv260_system_wrapper.bit]
write_bitstream -force $bit
# The fixed XSA exporter looks for the bitstream in the project implementation run.
set run_dir [get_property DIRECTORY [get_runs impl_1]]
file mkdir $run_dir
file copy -force $bit [file join $run_dir [file tail $bit]]
write_hw_platform -fixed -include_bit -force [file join $work m2s_kv260.xsa]
