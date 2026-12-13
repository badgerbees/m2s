# KV260 shared_5m full-chip closure

Vivado 2026.1 closed the KV260 PS–PL design at a nominal 125 MHz. The PS preset reports 124,998,749 Hz. The timing summary reports +0.033 ns setup and +0.010 ns hold, with zero routing errors. Verilator measured 9,322 PL cycles/token over the 96-position sweep, or approximately 13,409 tokens/s at the PS clock. It matched 393,216 logits and 192 greedy token replies across the two sequences. Processor software, PS transport and vendor IP latency are outside the throughput calculation.

Vivado estimates 4.455 W on chip using vectorless activity for the full PS+PL design. The earlier 2.764 W SAIF estimate covers the OOC PL core and uses a different power boundary.

Vivado exported both deployment files. The XSA contains the hardware handoff and a bitstream with the same configuration payload as the standalone bitstream. Its exporter emitted a device-name warning. Vitis import and physical board bring-up are pending.

| Artifact | SHA-256 |
|---|---|
| kv260_system_wrapper.bit | 88dc69289c7ce211c66ef23d48dea2390f646da9939abb3e1cd1f74b77a1a6e5 |
| m2s_kv260.xsa | fab6ae67081d20fbf54938a7f8b73e209735dba2ad3c3f80edffd933fe34e4b9 |

[Timing](timing_summary.rpt) · [Routing](route_status.rpt) · [Utilization](utilization.rpt) · [Power](power.rpt) · [Verilator replay](verified_mmio.json) · [Reproduction instructions](../../../hw/boards/kv260/README.md)
