# KV260 PS–PL full-chip build

This flow links the verified `shared_5m` core behind a registered AXI4-Lite slave on the K26. The block design uses the KV260 SOM 1.4 preset, the PS `M_AXI_HPM0_LPD` port, a five-channel AXI register slice in Light mode, an AXI4-to-AXI4-Lite protocol converter, and synchronized PL reset. The PS requests a nominal 125 MHz PL clock. The reports record the frequency resolved by the board preset.

## Build and verify

Run the preparation step where Verilator is installed. It checks the existing EDIF against its archived RTL and trajectory fingerprints and replays all 192 tokens and 393,216 logits through the AXI4-Lite wrapper. The replay measures single-request PL cycles through the wrapper, with AXI addresses and data driven directly in simulation. Processor software, PS transport, and vendor IP latency are outside that measurement.

The full-context replay of the registered wrapper matched all 393,216 logits and all 192 replies. It took **9,322 PL cycles per token** on average over the 96-position sweep (8,690 at position 1, 10,178 at position 95, and 10,202 at position 96). The direct token-stream replay averaged 9,320 cycles. The two-cycle delta covers the write capture and registered read response in this test.

```bash
python -m scripts.run_kv260_fullchip prepare
```

For a fresh mapped core, prepare the EDIF first with `python -m scripts.run_kv260_vivado --profile shared_5m --prepare-edif --prepared-dir build/shared-edif`. Then run the preparation command with `--core-dir build/shared-edif`.

On the native Vivado host, install the [KV260 SOM 1.4 board preset](https://github.com/Xilinx/XilinxBoardStore/tree/1ab1c3f13f997e4e5726644cfd8bf6a68f03102a/boards/Xilinx/kv260_som/1.4). If the board files are outside Vivado's catalog, set `M2S_KV260_BOARD_REPO` to the directory containing the board repository before running the build.

```powershell
python -m scripts.run_kv260_fullchip build --vivado 'C:\AMDDesignTools\2026.1\Vivado\bin\vivado.bat'
```

Reports are written to `reports/kv260_fullchip/`. That includes timing, utilization, route status, DRC, vectorless power, and the MMIO address map. The build gates export on clean routing, timing and timing coverage. Successful artifacts are `build/kv260_fullchip/implementation/kv260_system_wrapper.bit` and `build/kv260_fullchip/implementation/m2s_kv260.xsa`. A new `--reports` directory keeps previous reports available. Use a fresh `--work` directory and prepare it before a fresh implementation.

## Token registers

The default address segment starts at `0x80000000`. Use aligned 32-bit MMIO accesses.

| Offset | Access | Behavior |
|---|---|---|
| `0x00` | Write | Low 16 bits carry a boot word or token. Both low byte strobes must be set. For tokens, bit 16 requests a fresh sequence when byte lane 2 is enabled. The write response waits for the core to accept the word. |
| `0x04` | Read | Low 16 bits carry the next token and bit 16 is the end-of-reply flag. Reading pops the reply and the transaction waits until the core has one. |
| `0x08` | Read | Bit 0 is core input ready for an unmarked word. Bit 1 is reply available. |

After releasing reset, write the staged `kv260_boot.mem` words in order. Submit one inference token at a time and consume its reply before sending the next. Mark the first token of a new sequence and restart by the 96-token context limit. Poll the reply-ready flag if software needs a nonblocking check. Unsupported offsets and writes with incomplete data strobes return AXI `SLVERR`.
