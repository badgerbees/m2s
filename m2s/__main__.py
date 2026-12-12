# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Command-line interface for the Model-to-Silicon Compiler (M2S)."""

import argparse
import json
import os
from pathlib import Path
import subprocess

from rtl_gen import gen_baseline, gen_opt, tiled
from sim.run import verify
from sim.tiled import verify_tiled
from sim.transformer import verify_transformer
from sim.kv260 import verify_kv260
from .codegen_hybrid import compile_hybrid
from .codegen_kv260 import DEVICE as KV260_DEVICE, SHARED_HYBRID_LANES, compile_kv260, compile_kv260_5m, compile_kv260_bpe, LEGACY_SHARED_5M, SHARED_5M
from .codegen_transformer import compile_transformer


ROOT = Path(__file__).resolve().parents[1]
TARGETS = {
    "tangnano20k": "GW2AR-LV18QN88C8/I7",
    "tangprimer20k": "GW2A-LV18PG256C8/I7",
    "ecp5": "LFE5U-85F-6BG381C",
    "kv260": KV260_DEVICE,
}


def add_compiler_args(parser):
    parser.add_argument("--weights", type=Path, required=True, help="exported ternary weights JSON")
    parser.add_argument("--mode", choices=("unrolled", "tiled", "hybrid"), default="unrolled")
    parser.add_argument("--ii", type=int, choices=(1, 2, 4),
                        help="initiation interval in clocks (default: 2)")
    parser.add_argument("--delta-gating", action="store_true", help="enable delta updates and clock enables")
    parser.add_argument("--tau", type=int, choices=range(16), default=0, metavar="0..15",
                        help="input deadband in int4 steps (default: 0)")
    parser.add_argument("--output", type=Path, help="output directory")
    parser.add_argument("--lanes", type=int, choices=(4, 8, 16, 32, 64, 512, 1024, 2048),
                        help="memory-backed lanes (shared 5M hybrid defaults to 1,024)")
    parser.add_argument("--accumulator-bits", type=int, choices=(16, 24), help="BRAM-backed accumulator width (default: 16)")
    parser.add_argument("--pin-output-rows", type=int, help="hybrid output rows to hardwire (default: up to 4)")


def compile_rtl(args, output):
    layers, shifts = gen_baseline.load_weights(args.weights)
    if args.ii == 1:
        rtl, metadata = gen_baseline.emit_model(layers, shifts)
    else:
        rtl, metadata = gen_opt.emit_model(layers, shifts, 4 // args.ii,
                                           delta=args.delta_gating, tau=args.tau, ce=args.delta_gating)
    if args.command == "compile":
        metadata.update(target=args.target, device=TARGETS[args.target])
    gen_baseline.write_model(output, rtl, metadata)
    print(f"Wrote {output / 'm2s_core.sv'} (II={metadata['initiation_interval']}, "
          f"latency {metadata['latency_cycles']} cycles)", flush=True)


def checkout():
    cwd = Path.cwd()
    return next((path for path in (ROOT, cwd, *cwd.parents)
                 if (path / "Makefile").is_file() and (path / "synth/run.py").is_file()), None)


def main():
    parser = argparse.ArgumentParser(prog="m2s", description=__doc__,
                                     epilog="Source at https://github.com/badgerbees/m2s")
    commands = parser.add_subparsers(dest="command", required=True)
    compile_cmd = commands.add_parser("compile", help="emit SystemVerilog and target metadata")
    compile_cmd.add_argument("--target", choices=TARGETS, default="tangnano20k")
    add_compiler_args(compile_cmd)
    verify_cmd = commands.add_parser("verify", help="compile and replay golden outputs in Verilator")
    verify_cmd.add_argument("--target", choices=TARGETS, default="tangnano20k")
    verify_cmd.add_argument("--trajectory", type=Path, required=True, help="PyTorch input/output vectors JSON")
    add_compiler_args(verify_cmd)
    commands.add_parser("benchmark", help="run the checkout's FPGA benchmark suite")
    args = parser.parse_args()

    try:
        if args.command == "benchmark":
            worktree = checkout()
            if worktree is None:
                parser.error("benchmark requires a Model-to-Silicon Compiler checkout")
            subprocess.run(["make", "benchmark"], cwd=worktree, check=True)
            return

        command = compile_cmd if args.command == "compile" else verify_cmd
        subdir = args.target if args.command == "compile" else "verify"
        if args.command == "verify":
            worktree = checkout()
            if worktree is not None:
                tool_bin = worktree / "tools/oss-cad-suite/bin"
                if (tool_bin / "verilator").is_file():
                    os.environ["PATH"] = f"{tool_bin}{os.pathsep}{os.environ.get('PATH', '')}"
        model = json.loads(args.weights.read_text(encoding="utf-8"))
        if model.get("model_type") in (SHARED_5M, LEGACY_SHARED_5M):
            supported = {"tiled":(None,32),"hybrid":(None,512,1024,2048)}.get(args.mode,())
            if args.target != "kv260" or args.lanes not in supported:
                command.error("The shared 5M profile requires KV260 with 32 tiled lanes or 512/1,024/2,048 hybrid lanes")
            if (args.ii is not None or args.accumulator_bits is not None or args.pin_output_rows is not None
                    or args.delta_gating or args.tau):
                command.error("The shared 5M profile uses fixed accumulator widths and zero-lane clock enables")
            variant = "hybrid-2048" if args.mode == "hybrid" and (args.lanes or SHARED_HYBRID_LANES) == 2048 else args.mode
            output = (args.output or Path("build/kv260_transformer/shared_5m")/variant).resolve()
            config = compile_kv260_5m(model,output,args.mode,args.lanes)
            print(f"Wrote {output / 'm2s_kv260_shared_top.sv'} ({config['lanes']} lanes, 96-token context)",flush=True)
            if args.command == "verify":
                verify_kv260(output,args.trajectory.resolve())
            return
        if model.get("model_type") == "kv260_bpe":
            if args.target != "kv260" or args.mode != "hybrid" or args.lanes not in (None,512):
                command.error("The KV260 BPE export requires --target kv260 --mode hybrid with 512 lanes")
            if (args.ii is not None or args.accumulator_bits is not None or args.pin_output_rows is not None
                    or args.delta_gating or args.tau):
                command.error("The BPE core uses fixed accumulator widths and zero-lane clock enables")
            output = (args.output or Path("build/kv260_transformer/bpe")).resolve()
            config = compile_kv260_bpe(model,output)
            print(f"Wrote {output / 'm2s_kv260_bpe_top.sv'} ({config['lanes']} lanes, 2,048 BPE tokens)",flush=True)
            if args.command == "verify":
                verify_kv260(output,args.trajectory.resolve())
            return
        if args.target == "kv260" or model.get("model_type") == "kv260_transformer":
            if args.target != "kv260" or model.get("model_type") != "kv260_transformer":
                command.error("KV260 requires a KV260 Transformer export and --target kv260")
            lanes = {"tiled":32,"hybrid":512}.get(args.mode)
            if lanes is None or args.lanes not in (None,lanes):
                command.error("KV260 requires 32-lane tiled or 512-lane hybrid mode")
            if (args.ii is not None or args.accumulator_bits is not None or args.pin_output_rows is not None
                    or (args.mode == "tiled" and (args.delta_gating or args.tau))):
                command.error("KV260 has fixed projection widths, with delta controls in hybrid mode")
            output = (args.output or Path("build/kv260_transformer") / args.mode).resolve()
            config = compile_kv260(model,output,args.mode,args.tau)
            print(f"Wrote {output / 'm2s_kv260_top.sv'} ({config['lanes']} lanes, 512-token cache)",flush=True)
            if args.command == "verify":
                verify_kv260(output,args.trajectory.resolve())
            return
        if model.get("model_type") == "tiny_transformer":
            if args.mode not in ("tiled", "hybrid") or args.target != "tangnano20k":
                command.error("Tiny Transformer requires tiled or hybrid mode on tangnano20k")
            if (args.ii is not None or args.delta_gating or args.tau or args.lanes is not None or
                    args.accumulator_bits is not None or args.pin_output_rows is not None):
                command.error("MLP datapath options do not apply to the fixed Tiny Transformer engine")
            output = (args.output or Path("build/tiny_transformer") / args.mode / subdir).resolve()
            config = compile_transformer(model,output,args.mode)
            print(f"Wrote {output / 'm2s_transformer_core.sv'} and a {config['max_seq']}-entry KV cache",flush=True)
            if args.command == "verify":
                verify_transformer(output,args.trajectory.resolve())
            return
        if args.mode in ("tiled", "hybrid"):
            if args.target != "tangnano20k":
                command.error(f"the {args.mode} target is tangnano20k")
            if args.ii is not None or (args.mode == "tiled" and (args.delta_gating or args.tau)):
                command.error("--ii is unrolled, and delta controls require unrolled or hybrid mode")
            output = (args.output or Path("build") / args.mode / subdir).resolve()
            if args.mode == "hybrid":
                config = compile_hybrid(args.weights, output, args.lanes or 32,
                                        args.accumulator_bits or 16, args.tau, args.pin_output_rows)
            else:
                if args.pin_output_rows is not None:
                    command.error("--pin-output-rows requires hybrid mode")
                config = tiled.compile_tiled(args.weights, output, args.lanes or 32, args.accumulator_bits or 16)
            memories = "weights.mem" if args.mode == "tiled" else "packed weight memories"
            print(f"Wrote {output / f'm2s_{args.mode}_core.sv'} and {memories} "
                  f"({config['weight_count']:,} weights, {config['latency_cycles']:,} cycles)", flush=True)
        else:
            if args.pin_output_rows is not None:
                command.error("--pin-output-rows requires hybrid mode")
            if args.lanes is not None or args.accumulator_bits is not None:
                command.error("--lanes and --accumulator-bits are tiled options")
            args.ii = args.ii or 2
            if args.tau and not args.delta_gating:
                command.error("--tau requires --delta-gating")
            if args.ii == 1 and args.delta_gating:
                command.error("--delta-gating requires --ii 2 or --ii 4")
            output = (args.output or Path("build") / subdir).resolve()
            compile_rtl(args, output)
        if args.command == "verify":
            (verify if args.mode == "unrolled" else verify_tiled)(output, args.trajectory.resolve())
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"m2s: {exc}\n")


if __name__ == "__main__":
    main()
