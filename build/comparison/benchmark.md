# M2S inference benchmark

## Trained CartPole-v1 policy

Mean held-out return 500.0/500 across 20 standard episodes. The 200-frame replay uses the policy's 500 Hz closed-loop trajectory from seed 500.

| Metric | ECP5-85F Baseline | ECP5-85F Optimized v1 | ECP5-85F Optimized v2 | Gowin GW2A-18 Baseline | Gowin GW2A-18 Optimized v1 | Gowin GW2A-18 Optimized v2 |
|---|---:|---:|---:|---:|---:|---:|
| Status | routed | routed | routed | routed | routed | routed |
| LUT4 sites | 7,099 | 5,843 | 9,212 | 7,519 | 6,418 | 9,106 |
| Tang Primer LUT utilization | — | — | — | 36.3% | 31.0% | 43.9% |
| Flip-flops | 1,278 | 3,946 | 5,933 | 1,414 | 4,330 | 6,317 |
| Block RAMs | 0 | 0 | 0 | 0 | 0 | 0 |
| Critical path (ns) | 11.360 | 5.740 | 6.732 | 10.628 | 4.550 | 5.078 |
| Fmax (MHz) | 88.03 | 174.22 | 148.54 | 94.09 | 219.78 | 196.93 |
| Latency (cycles) | 4 | 24 | 15 | 4 | 24 | 15 |
| Latency (ns) | 45.44 | 137.76 | 100.98 | 42.51 | 109.20 | 76.17 |
| Latency jitter (ns) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Initiation interval | 1 | 4 | 2 | 1 | 4 | 2 |
| Peak inferences/sec | 88,028,175 | 43,554,008 | 74,272,133 | 94,091,080 | 54,945,053 | 98,463,959 |
| VCD bit-toggle reduction | — | — | 7.0454% | — | — | 7.0454% |

Identical II=2 replay windows recorded 1,191,863 ungated VCD bit transitions and 1,107,891 gated transitions. The counter includes the clock and counts each aliased identifier once.

Latency and jitter cover accepted inputs at a fixed clock. Peak throughput uses post-route Fmax divided by initiation interval. Gowin includes the six-pin routing harness. Block RAM means BSRAM on Gowin and DP16KD on ECP5.

## Seeded-weight fixture

| Metric | ECP5-85F Baseline | ECP5-85F Optimized v1 | Gowin GW2A-18 Baseline | Gowin GW2A-18 Optimized v1 |
|---|---:|---:|---:|---:|
| Status | routed | routed | over capacity | routed |
| LUT4 sites | 39,063 | 14,174 | 35,213 | 15,847 |
| Tang Primer LUT utilization | — | — | 169.8% | 76.4% |
| Flip-flops | 5,035 | 9,632 | 5,155 | 10,016 |
| Block RAMs | 0 | 0 | 0 | 0 |
| Critical path (ns) | 16.087 | 7.955 | — | 5.066 |
| Fmax (MHz) | 62.16 | 125.71 | — | 197.39 |
| Latency (cycles) | 4 | 25 | 4 | 25 |
| Latency (ns) | 64.35 | 198.88 | — | 126.65 |
| Initiation interval | 1 | 4 | 1 | 4 |
| Peak inferences/sec | 62,161,995 | 31,426,775 | — | 49,348,598 |

## Two-plane seeded-weight check

The original dense fixture uses the same two-plane compiler with delta gating disabled.

| Metric | Gowin GW2A-18 two-plane |
|---|---:|
| Status | routed |
| LUT4 sites | 19,190 |
| Tang Primer LUT utilization | 92.5% |
| Flip-flops | 7,836 |
| Block RAMs | 0 |
| Critical path (ns) | 8.832 |
| Fmax (MHz) | 113.22 |
| Latency (cycles) | 17 |
| Latency (ns) | 150.14 |
| Initiation interval | 2 |
| Peak inferences/sec | 56,612,320 |
