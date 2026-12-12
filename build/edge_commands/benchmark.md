# Edge Command / QA Parsing

The closed-set task maps English requests to one canonical intent string. The set contains 12 device command and question classes. The encoder uses training-selected word and bigram features. Normalized duplicates are removed within and across the published train, validation and test splits. [CLINC150 dataset](https://github.com/clinc/oos-eval/tree/828f8093932c8fe6ca7936c3d2e52903b1c523de)

| Measure | Result |
|---|---:|
| Train / validation / held-out requests | 1,199 / 239 / 359 |
| Held-out exact-match accuracy | **93.59%** (336/359) |
| Verilator parity | 100% across 4,308 logits and 359 action IDs |
| ECP5-85F out-of-context Fmax | 60.46 MHz |
| Action latency | 6 cycles |
| Peak core throughput | 60,463,150 action tokens/s |

Each inference yields one RTL argmax action ID, counted as one task token. The host encodes text and maps the ID to its canonical string. Throughput is the post-route core rate and excludes those host steps and transport.
