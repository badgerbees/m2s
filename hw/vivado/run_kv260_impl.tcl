# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

# Run from the staged RTL directory, optionally resuming from an implementation checkpoint.
if {$argc ni {3 4}} {
    error "usage: run_kv260_impl.tcl <4.000|5.000|6.668|8.000|9.092> <sources.txt> <report-directory> ?checkpoint?"
}
lassign $argv period manifest out checkpoint
if {$period ni {4.000 5.000 6.668 8.000 9.092}} {
    error "expected a supported KV260 target clock period"
}
set_param general.maxThreads 4
set part xck26-sfvc784-2lv-c
set top m2s_kv260_top
set packing_pass [info exists ::env(M2S_KV260_PACKING_PASS)]
set congestion_pass [info exists ::env(M2S_KV260_CONGESTION_PASS)]
file mkdir $out
# Check the slower clock against the completed physical route.
if {$period eq "5.000" && [file tail $checkpoint] eq "placed.dcp" &&
    [file isfile [file join [file dirname $checkpoint] routed.dcp]]} {
    set checkpoint [file join [file dirname $checkpoint] routed.dcp]
}
proc save_stage {out stage} {
    set pending [file join $out ${stage}.pending.dcp]
    write_checkpoint -force $pending
    file rename -force $pending [file join $out ${stage}.dcp]
}
proc read_core_constraints {out period} {
    set path [file join $out core.xdc]
    set xdc [open $path w]
    puts $xdc [format {create_clock -name fabric -period %s [get_ports clk]} $period]
    # Budget only the routed core. The AXI ports and synchronous reset share clk.
    puts $xdc {set_input_delay -clock [get_clocks fabric] 0.000 [get_ports -filter {DIRECTION == IN && NAME != clk}]}
    puts $xdc {set_output_delay -clock [get_clocks fabric] 0.000 [get_ports -filter {DIRECTION == OUT}]}
    close $xdc
    read_xdc $path
}
proc remap_small_control_sets {out} {
    # Total enable load bounds every individual control set using that enable.
    set loads [dict create]
    set input [open [file join $out control_sets_before.rpt] r]
    set details 0
    while {[gets $input line] >= 0} {
        if {[string trim $line] eq {4. Detailed Control Set Information}} { set details 1 }
        if {!$details || ![string match {|*|} $line]} { continue }
        set columns [split [string trim $line |] |]
        if {[llength $columns] != 6} { continue }
        set enable [string trim [lindex $columns 1]]
        set count [string trim [lindex $columns 4]]
        if {$enable ne {} && [string is integer -strict $count]} { dict incr loads $enable $count }
    }
    close $input
    if {![dict size $loads]} { error {No enable load rows in the Vivado control-set report} }
    set patterns {}
    dict for {enable count} $loads {
        if {$count > 0 && $count <= 8} {
            lappend patterns [regsub -all {[][\.^$*+?(){}|\\]} $enable {\\&}]
        }
    }
    set report [open [file join $out control_set_remap.tsv] w]
    puts $report "enable\tff_count\tremap"
    set remapped 0
    if {[llength $patterns]} {
        set match [format {^(%s)$} [join $patterns |]]
        foreach net [get_nets -quiet -hierarchical -regexp $match] {
            set pins [get_pins -quiet -leaf -of_objects $net -filter {REF_PIN_NAME == CE && DIRECTION == IN}]
            if {![llength $pins]} { continue }
            set registers [get_cells -quiet -of_objects $pins -filter {REF_NAME =~ FD*}]
            set count [llength $registers]
            if {$count == 0 || $count > 8} { continue }
            set_property CONTROL_SET_REMAP ENABLE $registers
            puts $report [join [list [get_property NAME $net] $count ENABLE] "\t"]
            incr remapped $count
        }
    }
    close $report
    puts "Selected $remapped FFs for enable remapping in control sets of at most 8 FFs."
}
if {$checkpoint eq ""} {
    set fd [open $manifest r]
    set sources [split [string trim [read $fd]] \n]
    close $fd
    if {[llength $sources] == 0} { error "empty RTL manifest" }
    set mapped [expr {[llength $sources] == 1 && [file extension [string trim [lindex $sources 0]]] eq ".edf"}]
    if {$mapped} {
        read_edif [string trim [lindex $sources 0]]
    } else {
        foreach source $sources {
            read_verilog -sv [string trim $source]
        }
    }

    read_core_constraints $out $period

    if {$mapped} {
        link_design -top $top -part $part -mode out_of_context
    } else {
        synth_design -top $top -part $part -mode out_of_context -verilog_define SYNTHESIS
    }
    # Give an external fabric clock a legal clock-buffer location in the OOC run.
    set clock_source "in-core buffer"
    if {[llength [get_cells -quiet -hierarchical -filter {REF_NAME =~ BUFG*}]] == 0} {
        set sites [lsort -dictionary [get_sites -quiet BUFGCE_*]]
        if {[llength $sites] == 0} { error "no BUFGCE source sites on $part" }
        set clock_source [lindex $sites [expr {[llength $sites] / 2}]]
        set_property HD.CLK_SRC $clock_source [get_ports clk]
    }
    opt_design
    report_utilization -file [file join $out preplace_utilization.rpt]
    save_stage $out preplace
} else {
    open_checkpoint $checkpoint
    set previous [get_property PERIOD [get_clocks fabric]]
    if {$previous != $period} {
        set stage [file rootname [file tail $checkpoint]]
        set retime_route [expr {($previous == 4.000 && $period == 5.000 && $stage in {placed routed}) ||
            ($previous < $period && $period in {8.000 9.092} && $stage eq "routed")}]
        set reroute_150 [expr {$previous == 5.000 && $period == 6.668 &&
            ($stage eq "placed" || ($packing_pass && $stage eq "preplace"))}]
        if {!$retime_route && !$reroute_150} {
            error "checkpoint fabric clock does not match the requested period"
        }
        reset_timing
        read_core_constraints $out $period
        set kind [dict get {preplace netlist placed placement routed routing} $stage]
        set fd [open [file join $out ${kind}_seed_mhz.txt] w]
        puts $fd [expr {round(1000.0 / $previous)}]
        close $fd
        save_stage $out $stage
    }
    set clock_source [get_property HD.CLK_SRC [get_ports clk]]
    if {$clock_source eq ""} { set clock_source "in-core buffer" }
}
if {$packing_pass && [file tail $checkpoint] eq "preplace.dcp"} {
    report_control_sets -verbose -file [file join $out control_sets_before.rpt]
    if {$period eq "5.000"} { remap_small_control_sets $out }
    opt_design -directive ExploreArea
    report_control_sets -verbose -file [file join $out control_sets_after.rpt]
    report_utilization -file [file join $out packing_utilization.rpt]
    save_stage $out packed
} elseif {[file tail $checkpoint] eq "preplace.dcp" && [info exists ::env(M2S_KV260_PACKING_RECOVERY)]} {
    opt_design -control_set_merge -merge_equivalent_drivers
    report_utilization -file [file join $out packing_utilization.rpt]
    save_stage $out packed
}
if {[file tail $checkpoint] ni {placed.dcp routed.dcp}} {
    set placement [expr {$period eq "4.000" ? "Explore" : "RuntimeOptimized"}]
    if {$packing_pass} {
        set placement [expr {$period eq "5.000" ? "ExtraNetDelay_low" : "Explore"}]
    }
    if {$congestion_pass} {
        if {$period ne "6.668" || ![info exists ::env(M2S_KV260_PREPLACE_LUT_LIMIT)]} {
            error {Congestion-focused placement needs the 150 MHz clock and a pre-placement LUT limit}
        }
        set report [open [file join $out preplace_utilization.rpt] r]
        set utilization [read $report]
        close $report
        if {![regexp -line {^\|\s*CLB LUTs\*?\s*\|\s*([0-9,]+)} $utilization -> count]} {
            error {Could not verify pre-placement headroom}
        }
        set luts [string map {, {}} $count]
        set limit $::env(M2S_KV260_PREPLACE_LUT_LIMIT)
        if {$luts > $limit} { error "Pre-placement LUT count $luts exceeds the headroom limit $limit" }
        puts "Pre-placement LUT count: $luts (limit: $limit)."
        report_high_fanout_nets -max_nets 25 -file [file join $out preplace_high_fanout_nets.rpt]
        set placement AltSpreadLogic_high
    }
    set placement_args [list -directive $placement]
    if {[info exists ::env(M2S_KV260_PACKING_RECOVERY)]} {
        lappend placement_args -no_psip
    }
    place_design {*}$placement_args
    save_stage $out placed
    if {$congestion_pass} {
        report_utilization -file [file join $out placement_utilization.rpt]
    }
}
if {[file tail $checkpoint] ne "routed.dcp"} {
    phys_opt_design -hold_fix
    set routing [expr {$packing_pass || $period eq "4.000" ? "Default" : "RuntimeOptimized"}]
    if {$congestion_pass} { set routing AggressiveExplore }
    route_design -directive $routing
    save_stage $out routed
}

report_route_status -file [file join $out route_status.rpt]
report_utilization -file [file join $out utilization.rpt]
report_timing_summary -delay_type min_max -report_unconstrained -max_paths 10 \
    -file [file join $out timing_summary.rpt]

# The staged SAIF, if present, is for this attempt's target clock period.
set activity vectorless
set saif [file join $out activity.saif]
if {[file exists [file join $out activity.vivado.saif]]} {
    set saif [file join $out activity.vivado.saif]
}
if {[file exists $saif]} {
    set fd [open [file join $out saif_scope.txt] r]
    set scope [string trim [read $fd]]
    close $fd
    read_saif -strip_path $scope -out_file [file join $out saif_mapping.rpt] $saif
    set activity saif
}
report_power -file [file join $out power.rpt]

# Export exact slack and primitive counts from the routed design database.
set setup [get_timing_paths -setup -max_paths 1 -nworst 1 -sort_by slack]
set hold [get_timing_paths -hold -max_paths 1 -nworst 1 -sort_by slack]
if {[llength $setup] != 1 || [llength $hold] != 1} {
    error "expected constrained setup and hold paths"
}
# An out-of-context clock net can include a documented gap at its top-level port.
set gaps [report_route_status -route_type GAPS -return_nets]
set internal_gaps 0
foreach gap $gaps {
    if {[llength [get_ports -quiet -of_objects $gap]] == 0} { incr internal_gaps }
}
set pending [file join $out metrics.pending.tsv]
set fd [open $pending w]
foreach {key value} [list vivado [version -short] part $part period_ns [get_property PERIOD [get_clocks fabric]] \
        clock_source $clock_source activity $activity wns_ns [get_property SLACK $setup] \
        whs_ns [get_property SLACK $hold] fully_routed [report_route_status -boolean_check ROUTED_FULLY] \
        routing_errors [report_route_status -boolean_check ERRORS_IN_ROUTES] \
        route_gaps [llength $gaps] internal_route_gaps $internal_gaps] {
    puts $fd "$key\t$value"
}
foreach {key filter} {
    lut6 {REF_NAME == LUT6}
    lut6_2 {REF_NAME == LUT6_2}
    ff {REF_NAME =~ FD*}
    dsp48e2 {REF_NAME == DSP48E2}
    bram36 {REF_NAME == RAMB36E2 || REF_NAME == FIFO36E2}
    bram18 {REF_NAME == RAMB18E2 || REF_NAME == FIFO18E2}
    uram288 {REF_NAME == URAM288 || REF_NAME == URAM288_BASE}
} {
    puts $fd "$key\t[llength [get_cells -quiet -hierarchical -filter $filter]]"
}
close $fd
file rename -force $pending [file join $out metrics.tsv]

if {[info exists ::env(M2S_KV260_REPORT_CORE_TIMING)]} {
    # Keep the original timing constraints and reports. Name the boundary
    # path groups so fabric-only slack can also be reported.
    group_path -name axi_input -from [get_ports -filter {DIRECTION == IN && NAME != clk}]
    group_path -name axi_output -to [get_ports -filter {DIRECTION == OUT}]
    report_timing -group fabric -delay_type min_max -max_paths 10 -file [file join $out core_timing.rpt]
    set fd [open [file join $out core_timing.tsv] w]
    foreach mode {setup hold} {
        set path [get_timing_paths -group fabric -$mode -max_paths 1 -nworst 1 -sort_by slack]
        if {[llength $path] != 1} { error "expected an internal fabric $mode path" }
        puts $fd "${mode}_slack_ns\t[get_property SLACK $path]"
        puts $fd "${mode}_requirement_ns\t[get_property REQUIREMENT $path]"
        puts $fd "${mode}_start\t[get_property STARTPOINT_PIN $path]"
        puts $fd "${mode}_end\t[get_property ENDPOINT_PIN $path]"
    }
    close $fd
}
