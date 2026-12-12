# Flagship shared_5m KV260 benchmark

M2S's flagship `shared_5m` is a compact proof-of-concept language model with 4.92M weight-shared ternary parameters and a 96-token context. It tests bit-exact lowering and zero-external-DRAM decode. The checkpoint used for timing scored **32.72** held-out perplexity. The separate continued-training checkpoint scored **16.83**.

<!-- kv260-vivado:start -->
## Vivado post-route timing and Verilator parity

Verilator matched 192 token replies and 393,216 logits for the staged RTL.
The Vivado flow uses out-of-context AXI core constraints with synchronous ports and zero external I/O delay. Synthesis used `Yosys 0.71+218 (git sha1 6291ebf7e, Release, Clang /usr/bin/clang++ 21.1.8)` and native Windows Vivado implemented the EDIF netlist.

| Checked clock | Full OOC timing | WNS (ns) | WHS (ns) | WPWS (ns) | CLB LUT sites | LUT6 / LUT6_2 | FF | DSP48E2 | BRAM36 cells / equivalents | URAM288 | Estimated on-chip W | Calculated tokens/s | Estimated tokens/J |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 150 MHz | Open | -1.061 | -1.954 | 2.534 | 82,024 | 16,886 / 0 | 59,104 | 1,152 | 132 / 136 | 58 | 3.258 (saif) | — | — |
| 125 MHz | Open | 0.271 | -1.954 | 3.200 | 82,024 | 16,886 / 0 | 59,104 | 1,152 | 132 / 136 | 58 | 2.764 (saif) | — | — |

Rates use 894,720 Verilator cycles over 96 tokens in the 96-position context sweep. Clock rates come from static timing checks on the routed OOC design. Power and energy efficiency are on-chip estimates.

Each archived SAIF trace covers 16 decode replies after initialization and prompt prefill.

Vivado estimated switching activity for nets outside the SAIF mapping.

Vivado 2026.1 at 150 MHz. Used `place_design -directive AltSpreadLogic_high` and `phys_opt_design -hold_fix` and `route_design -directive AggressiveExplore`. [Timing](vivado/run-j_10hofs/150mhz/timing_summary.rpt) · [Utilization](vivado/run-j_10hofs/150mhz/utilization.rpt) · [Power](vivado/run-j_10hofs/150mhz/power.rpt) · [Route status](vivado/run-j_10hofs/150mhz/route_status.rpt) · [SAIF unmatched nets](vivado/run-j_10hofs/150mhz/saif_mapping.rpt), 16,713 of 216,098 design nets matched (7.7%)
Power annotation clock was 149,970,006 Hz (6.668 ns period).
Vivado 2026.1 at 125 MHz. Static timing and power were rechecked on the 150 MHz route. [Timing](vivado/run-j_10hofs/125mhz/timing_summary.rpt) · [Utilization](vivado/run-j_10hofs/125mhz/utilization.rpt) · [Power](vivado/run-j_10hofs/125mhz/power.rpt) · [Route status](vivado/run-j_10hofs/125mhz/route_status.rpt) · [SAIF unmatched nets](vivado/run-j_10hofs/125mhz/saif_mapping.rpt), 16,713 of 216,098 design nets matched (7.7%)
Power annotation clock was 125,000,000 Hz (8.000 ns period).
At 125 MHz, post-route internal fabric timing is closed (OOC core, not yet on-board), with +0.271 ns setup and +0.010 ns hold. Internal hold slack is provisional pending PS–PL wrapper integration. Separate AXI path groups retain the zero-delay I/O model. The full OOC check reports -1.954 ns hold slack. [Internal timing](vivado/run-j_10hofs/125mhz/core_timing.rpt)
Verilator cycles and the checked core clock give 13,412 tokens/s. At 2.764 W of estimated on-chip SAIF core power (7.7% net toggle coverage), the calculated efficiency is 4,852 tokens/J.
Setup-derived core Fmax is 129.383 MHz (129,382,844 Hz), calculated from the checked period and worst internal setup slack. The timing-checked point is 125 MHz.

<!-- kv260-vivado:end -->

The 125 MHz result is a post-route internal fabric closure (OOC core, not yet on-board). The **+0.010 ns** hold margin is provisional pending PS–PL wrapper integration, and AXI boundary hold remains open at **−1.954 ns**. A full PS–PL `.bit` and physical KV260 execution remain pending. Links to raw Vivado reports and replay manifests refer to local generated artifacts.

## Reference comparison

| System | Decode rate | Power and measurement scope |
|---|---:|---|
| M2S `shared_5m` on KV260 | 13,412 tokens/s calculated at 125 MHz from Verilator cycles. Post-route internal fabric closed (OOC core, not yet on-board). | 2.764 W estimated on-chip SAIF core power (7.7% net toggle coverage), yielding an estimated 4,852 tokens/J. |
| Unoptimized single-thread FP32 PyTorch reference, same checkpoint | 343 tokens/s measured on an i9-14900HX | Power unreported. [CPU benchmark](../../cpu_baseline/benchmark.md) |
| Lamb Labs KV260, architectural reference | 12,000 FPGA token steps/s reported on a physical KV260 | [Published throughput](https://lamb-labs.com/) |

`shared_5m` targets the same architectural envelope as the external reference: a sub-5M model with a 96-token context and zero external DRAM reads during decode on `xck26`. The checkpoints differ, and topology, token definitions, and workload may differ. The CPU row measures this FP32 reference implementation only.

M2S's `shared_5m` profile has 4,915,200 unique ternary parameters, six layer executions, width 512, eight heads, a 1,536-channel FFN, a tied rank-64 embedding and vocabulary projection, and 2,048 BPE tokens. Each consecutive layer pair shares its attention weights. All six layers share the FFN. The int8 KV cache keeps separate state for all six layers and 96 positions.

Tiled uses direct ternary packing. Hybrid reads codebook packets from on-chip BRAM and UltraRAM banks. The 2,048-lane hybrid uses five trits per byte and reads 45 trits per 72-bit bank port. It maps 98,304 attention and 32,768 FFN coefficients into 3,277 dedicated LUT cells. These are the first input tiles of each row group. The other attention tiles still read on-chip RAM. The projection reduction uses 256 DSP48E2 slices in FOUR12 mode. Consecutive row groups issue continuously and projection activations pass through registers. Key scoring overlaps the V projection. The DSP divider retains signed remainders. The checkpoint has no RMSNorm operator. All 3,145,728 attention coefficients would occupy at least 78,644 LUT6 truth tables with fixed five-trit packing, before decoding or computation. The 2,048-lane core loads its BRAM and UltraRAM weight banks once over AXI after reset. The other cores initialize their BRAM weight pages in configuration and load the remaining weights over AXI. Inference uses resident weights and cache with zero external DDR reads. [AMD UltraRAM initialization](https://docs.amd.com/r/en-US/ug573-ultrascale-memory-resources/UltraRAM-Key-Features)

The original 4,000-step checkpoint scored 24.73 PPL on the legacy validation prefix windows. The throughput harness checks two full 96-token sequences with greedy feedback. Tiled matched 393,216 logits and 192 greedy replies and hybrid (prior) matched 393,216 logits and 192 greedy replies and hybrid matched 393,216 logits and 192 greedy replies.

The synthesis table below predates the two-stage token selector used in the 200 MHz Vivado run. The pipelined selector passed the same 393,216 logits and 192 tokens and measured 8,283 cycles at position 1, 8,915 mean, and 9,795 at position 96. [Verilator evidence](vivado/verified/verified.json)

The initial 200 MHz attempt reached detailed placement, where Vivado reported that the remaining cells required 12,827 compatible CLBs and only 12,752 were available. The retry used the saved checkpoint after equivalent-driver merging and disabled in-placer physical synthesis with `-no_psip`. Control sets fell from 800 to 600, while Vivado's combined LUT count rose from 103,357 to 105,089. The retry required 13,038 compatible CLBs. The 150 MHz SAIF passed replay and was reserved for a negative post-route hold result. Both 200 MHz attempts ended before routing. [Vivado batch log](vivado/run-x5o6ex0d/200mhz/vivado.log)

A later independent sweep reached detailed placement at both clocks. The 150 MHz job required 12,840 compatible CLBs. The 200 MHz job selectively remapped 169 FFs across 30 small enable groups and required 12,828 compatible CLBs. A 125 MHz attempt packs 1,944 LUT pairs into `LUT6_2` primitives using the same verified RTL and checks 124,416 truth-table entries before exporting the netlist. The archived cycle count projects to 14,021 tokens/s at an assumed 125 MHz. [Packing audit](vivado/run-g0p6qz_1/125mhz/lut_pack_audit.json)

## Congestion diagnosis and RTL trim

Native Vivado reported 104,799 CLB LUT sites, 86,926 FFs, 64 UltraRAMs, and 74 BRAM36 equivalents for the clean, flattened pre-place checkpoint. The later 125 MHz checkpoint occupied 14,628 of 14,640 CLBs after placement. The largest named pre-place fanouts included the dot pipeline enable at 9,345 loads, the attention state bit at 9,151, and two activation-block select bits at 6,303 loads each. [Vivado hierarchy](rtl-trim-diagnostics/hierarchical_utilization.rpt) · [25 highest-fanout nets](rtl-trim-diagnostics/high_fanout_nets.rpt) · [Archived 125 MHz placement](rtl-trim-diagnostics/archived_125_placement.rpt)

The flattened production checkpoint retains only the top-level hierarchy. A separate Yosys map of its verified RTL preserved module boundaries for attribution. Dot-engine counts include its decoder and reducer submodules. FF and LUT counts for the top row exclude all child modules.

| RTL scope | LUT primitives | FFs | URAM288 | Block RAM cells |
|---|---:|---:|---:|---:|
| Top-level datapath and control | 37,790 | 46,533 | 0 | 0 |
| 2,048-lane ternary dot engine | 32,607 | 15,284 | 0 | 0 |
| Attention and KV cache | 31,179 | 31,268 | 32 | 8 RAMB18 |
| Shared projection weights | 2,021 | 3 | 32 | 70 RAMB36 |

The old selector's mapped fan-in cone contained 3,635 LUT primitives, 819 FFs and 259 CARRY4s. The cone includes shared logic. The simulation-only logits shadow register was excluded from synthesis. The revised selector processes eight logits per cycle over a registered comparison tree and preserves lowest-ID tie breaking. The first replay of this selector passed all 192 tokens and 393,216 logits at 8,688 cycles at position 1, 9,320 mean, and 10,200 at position 96. At an assumed 150 MHz that projects to 16,094 tokens/s. The 150 MHz OOC timing check remained open. [Hierarchy mapping](rtl-trim-diagnostics/hierarchical-yosys.log) · [Selector replay](rtl-trim-final/verified.json)

The datapath stores hidden and residual activations in striped BRAMs. The KV read address increments in shared registers, six weight stripes move into BRAM, and attention reuses its weighted-sum read mux across the value MAC and divider. The dot engine enables the cascaded DSP48E2 A, B, and C registers together. Vivado Simulator checked 383 randomized four-lane results with enable bubbles against signed slice-wise sums. The final RTL replay matches 192 greedy replies and 393,216 logits with the same 9,320-cycle mean. [DSP48E2 primitive check](rtl-trim-diagnostics/dsp-alignment/check.log) · [Final replay](rtl-trim-physical/verified.json)

| Mapped resource | Archived Yosys build | Trimmed Yosys build |
|---|---:|---:|
| LUT1–LUT6 primitives | 104,170 | 83,746 |
| LUT6 primitives | — | 16,889 |
| Fabric FFs | 86,926 | 58,170 |
| DSP48E2 | 1,152 | 1,152 |
| URAM288 | 64 | 58 |
| BRAM36 equivalents | 74 | 136 |

Both columns use the flattened UltraScale+ mapper. Native Vivado reports 84,386 CLB LUT sites (72.05%) before placement, down 18,469 sites from the packed 125 MHz checkpoint at the same stage. That reduction is equivalent to 2,309 eight-LUT CLBs of capacity. Actual used CLBs are measured from Vivado placement. The 150 MHz build uses `AltSpreadLogic_high` placement and `AggressiveExplore` routing with a matching 16-reply SAIF capture. [Trimmed mapping](rtl-trim-physical/resources.json) · [Native pre-place utilization](vivado/run-j_10hofs/150mhz/preplace_utilization.rpt) · [SAIF manifest](rtl-trim-physical/power_activity.json)

At 150 MHz the trimmed design completed placement with 81,526 LUT sites and 14,016 occupied CLBs. The archived placement used 14,628 CLBs. The reduction of 612 occupied CLBs falls short of the 800-CLB target for placement occupancy. [Trimmed placement utilization](vivado/run-j_10hofs/150mhz/placement_utilization.rpt)

After routing, Vivado reports 82,024 LUT sites, 14,083 occupied CLBs, and zero routing errors. The original netlist occupied 545 more CLBs at placement. At the 150 MHz setup constraint, the longest path runs from an FFN activation BRAM through the zero-skip enable logic into a weight BRAM, with 4.542 ns of routing delay in its 6.871 ns data path. The worst hold path starts at `s_axis_tdata[0]`, an out-of-context port with zero modeled data path delay. [Routed utilization](vivado/run-j_10hofs/150mhz/utilization.rpt) · [Route status](vivado/run-j_10hofs/150mhz/route_status.rpt) · [150 MHz timing](vivado/run-j_10hofs/150mhz/timing_summary.rpt)

## Historical synthesis and clock projections

These tables cover earlier RTL revisions. Throughput at 200 and 250 MHz is calculated from Verilator cycles at assumed clocks.

| Mode | Lanes | URAM288 | BRAM36 equivalents | LUT6 | All LUT cells | DSP48E2 | Cycles at pos 1 | Mean cycles | Cycles at pos 95 | Cycles at pos 96 | SAIF bit transitions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tiled | 32 | 61 / 64 | 120 / 144 | 16,320 | 81,834 | 512 | 607,708 | 608,848.0 | 609,964 | 609,988 | 956,962,903 |
| hybrid (prior) | 1,024 | 56 / 64 | 100 / 144 | 18,334 | 109,764 | 512 | 18,407 | 19,547.0 | 20,663 | 20,687 | 259,479,529 |
| hybrid | 2,048 | 64 / 64 | 74 / 144 | 27,396 | 103,838 | 1,152 | 8,281 | 8,913.0 | 9,769 | 9,793 | 624,868,282 |

| Mode | Pos 1 at 200 MHz (tokens/s) | Pos 1 at 250 MHz (tokens/s) | Mean at 200 MHz (tokens/s) | Mean at 250 MHz (tokens/s) | Pos 96 at 200 MHz | Pos 96 at 250 MHz |
|---|---:|---:|---:|---:|---:|---:|
| tiled | 329 | 411 | 328 | 411 | 328 | 410 |
| hybrid (prior) | 10,865 | 13,582 | 10,232 | 12,790 | 9,668 | 12,085 |
| hybrid | 24,152 | 30,190 | 22,439 | 28,049 | 20,423 | 25,528 |

Positions are one-based. Position 95 is the penultimate step. The mean uses every position of the full-context replay. Cycle counts include simulated AXI token handshakes and exclude injected stalls and weight initialization. The historical SAIF transition column sums Verilator's named DUT bit transitions through four hierarchy levels on the same first token after initialization. It includes the initial traced sample and counts signal aliases by name.

Resource counts use `yosys synth_xilinx -family xcup -uram`. The LUT6 column counts that primitive type. All LUT cells includes LUT1 through LUT6 before physical packing. Assessing the 75,000-site budget requires a physical placement report. The open-source throughput table uses Verilator cycle projections at assumed clocks. The [Tang Nano 20K results](../../tiny_transformer/benchmark.md) use post-route timing for a board-targeted bitstream. The [ECP5-85F results](../../edge_commands/benchmark.md) use post-route out-of-context core timing.

## TinyStories task quality

Held-out validation PPL is **32.72** over 110,538 BPE targets from 512 stories. The validation target is below 6.0. Likelihood uses exact PyTorch logits with the checkpoint’s training temperature. Story windows score each next-token target once with up to 96 input tokens. The split excludes the validation prefix used during checkpoint selection.

Across 64 held-out prompts, **Rep-4 is 13.37%** and **Distinct-2 is 22.04%**. Rep-4 counts duplicate four-gram occurrences within a completion. Distinct-2 divides unique bigrams by all bigrams across completions. Both use case-folded words and stop the generated text at the first end-of-story token.

Verilator matched **100%** of 4,128 PyTorch token replies and 8,454,144 logits, including the independent cache-boundary replay. For the 3,072 decoded tokens, the cycle count projects to 22,875 / 28,594 tokens/s at assumed 200 / 250 MHz clocks. Each prompt uses 16 BPE tokens and a 48-token greedy budget.

## TinyStories continued-QAT checkpoint

This checkpoint used 13,000 additional QAT steps after the frozen baseline. Its checkpoint-selection PPL was 11.88.

Held-out validation PPL is **16.83** over 110,538 BPE targets from 512 stories. The validation target is below 6.0. Likelihood uses exact PyTorch logits with the checkpoint’s training temperature. Story windows score each next-token target once with up to 96 input tokens. The split excludes the validation prefix used during checkpoint selection.

Across 64 held-out prompts, **Rep-4 is 11.26%** and **Distinct-2 is 26.74%**. Rep-4 counts duplicate four-gram occurrences within a completion. Distinct-2 divides unique bigrams by all bigrams across completions. Both use case-folded words and stop the generated text at the first end-of-story token.

Verilator matched **100%** of 4,128 PyTorch token replies and 8,454,144 logits, including the independent cache-boundary replay. For the 3,072 decoded tokens, the cycle count projects to 22,875 / 28,594 tokens/s at assumed 200 / 250 MHz clocks. Each prompt uses 16 BPE tokens and a 48-token greedy budget.

Yosys mapped 27,396 native LUT6 cells, 103,838 total LUT cells, 64 URAM288s and 74 BRAM36 equivalents.

The hardware text comes from captured RTL replies at five evenly spaced prompt indices.

**Prompt 1**

> Once upon a time, there was a lively cat named Kitty.

**Hardware output**

> Kitty loved to play with her friends. One day, Kitty saw a big tree. She wanted to play with it.
> Kitty asked her friends, "Can I play with you?" The bird said, "Yes, I can play

**Prompt 2**

> Once upon a time, there was a lively little girl named Lily

**Hardware output**

> . Lily loved to play with her friends. One day, she found a big, red ball on the ground. She was very happy.
> Lily wanted to play with her ball, but she was not scared. She asked her mom,

**Prompt 3**

> Once upon a time, there was a little girl named Mia. Mia had

**Hardware output**

> a big red ball. She loved to play with her ball and play with her ball. One day, Mia went to the park. She saw a big tree. It was a little bird. The bird was very happy.
> Mia wanted

**Prompt 4**

> Once upon a time, there was a kind boy named Tim. Tim had

**Hardware output**

> a big red ball. He loved to play with his ball and play with his ball. One day, Tim saw a big red ball on the ground. He wanted to play with it.
> Tim went to the ball and said, "

**Prompt 5**

> Once upon a time, there was a little fish named Fin. Fin was

**Hardware output**

> a very big, red fish. He loved to play with his friends. One day, Fin saw a big tree. It was a little bird. The bird was very happy.
> Fin wanted to play with the bird. He saw a
