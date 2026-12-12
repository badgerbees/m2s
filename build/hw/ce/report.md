# Delta clock-enable sweep

Each Verilator replay matched all 200 frames against its PyTorch deadband reference.
VCD comparisons use identical inputs and the same simulation window.

| Deadband | Data-only toggles | CE toggles | Reduction vs. data-only | Reduction vs. ungated | Closed-loop return |
|---:|---:|---:|---:|---:|---:|
| 0 | 1,107,891 | 1,067,235 | 3.6697% | 10.4566% | 500/500 on 20/20 episodes |
| 1 | 200,496 | 184,006 | 8.2246% | 84.5615% | 500/500 on 20/20 episodes |

The 500 Hz rollout also reached 5,000/5,000 for both thresholds. The ungated trace uses the original no-deadband core. Whole-clock network switching and board power are outside this RTL activity count.
