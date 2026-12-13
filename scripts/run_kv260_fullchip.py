# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Replay the shared_5m AXI4-Lite wrapper and build the verified PS–PL design."""

import argparse
from pathlib import Path
from shutil import copyfile
import subprocess
from zipfile import ZipFile

from m2s.codegen_kv260 import SHARED_5M
from sim.kv260 import MMIO_WRAPPER, fingerprint, verify_kv260
from scripts.run_kv260_vivado import (
    BUILD, DEMO, ROOT, STAGED_EDIF, digest, find_vivado, read_json, recorded_result, vivado_command,
)

DEFAULT_WORK = ROOT/"build/kv260_fullchip"
TRAJECTORY = DEMO/SHARED_5M/"trajectory.json.gz"
TCL = ROOT/"scripts/build_kv260_fullchip.tcl"


def prepare(work, core_dir, workers):
    staged = work/"rtl"
    if core_dir:
        source = core_dir
        manifest = source/"edif.json"
        netlist = source/"mapped.edif"
    else:
        run = recorded_result(SHARED_5M)
        if not run or not run.get("edif"):
            raise ValueError("Prepare a verified shared_5m EDIF or pass --core-dir")
        source = BUILD/SHARED_5M/"vivado"/run["run"]/"rtl"
        manifest = BUILD/SHARED_5M/"vivado/results.json"
        netlist = source/STAGED_EDIF
    evidence = read_json(source/"verified.json")
    mapping = read_json(manifest)
    mapping = mapping.get("edif",mapping)
    if (fingerprint(source) != evidence["rtl"] or evidence["rtl"] != mapping["rtl"] or
            evidence["trajectory_sha256"] != digest(TRAJECTORY) or digest(netlist) != mapping["sha256"]):
        raise ValueError("The EDIF, RTL and PyTorch replay evidence disagree")
    staged.mkdir(parents=True,exist_ok=True)
    for name in (*evidence["rtl"],"verified.json"):
        copyfile(source/name,staged/name)
    copyfile(netlist,staged/STAGED_EDIF)
    (staged/"edif.sha256").write_text(mapping["sha256"]+"\n",encoding="ascii")
    proof = verify_kv260(staged,TRAJECTORY,mmio=True,workers=workers)
    view = proof["context_cycles"]
    mean = view["total"]/view["tokens"]
    print(f"AXI4-Lite boundary: {mean:,.2f} PL cycles/token over {view['tokens']} positions",flush=True)


def build(work, reports, launcher, resume_synth):
    staged = work/"rtl"
    proof = read_json(staged/"verified_mmio.json")
    if (proof["rtl"] != fingerprint(staged) or proof["trajectory_sha256"] != digest(TRAJECTORY) or
            proof["mmio_wrapper_sha256"] != digest(MMIO_WRAPPER) or
            proof["mmio_harness_sha256"] != digest(ROOT/"sim/kv260_mmio_tb.sv") or
            (proof["frames"],proof["logits"]) != (192,393216) or
            (staged/"edif.sha256").read_text().strip() != digest(staged/STAGED_EDIF)):
        raise ValueError("Run prepare to verify the exact wrapper and core for this build")
    implementation = work/"implementation"
    reports.mkdir(parents=True,exist_ok=True)
    args = ["-mode","batch","-nojournal","-nolog","-source",str(TCL),"-tclargs",
            str(staged/STAGED_EDIF),str(implementation),str(reports),"resume-synth" if resume_synth else "build"]
    log = reports/"vivado.log"
    with log.open("x",encoding="utf-8") as stream:
        print(f"Vivado full-chip log: {log}",flush=True)
        subprocess.run(vivado_command(launcher,args),cwd=work,stdout=stream,stderr=subprocess.STDOUT,check=True)
    bit = implementation/"kv260_system_wrapper.bit"
    with ZipFile(implementation/"m2s_kv260.xsa") as xsa:
        names = xsa.namelist()
        if not bit.stat().st_size or xsa.testzip() is not None or any(
            not any(name.endswith(suffix) for name in names) for suffix in (".bit", ".hwh")
        ):
            raise RuntimeError("The full hardware platform must contain a valid bitstream and hardware handoff")
    print(reports.joinpath("metrics.tsv").read_text(),end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","build"))
    parser.add_argument("--work",type=Path,default=DEFAULT_WORK)
    parser.add_argument("--core-dir",type=Path,help="Verified EDIF directory from --prepare-edif")
    parser.add_argument("--reports",type=Path,default=ROOT/"reports/kv260_fullchip")
    parser.add_argument("--vivado",help="Native Vivado launcher")
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--resume-synth",action="store_true",help="Reuse an existing generated block design")
    args = parser.parse_args()
    try:
        if args.phase == "prepare":
            prepare(args.work.resolve(),args.core_dir,args.workers)
        else:
            build(args.work.resolve(),args.reports.resolve(),find_vivado(args.vivado),args.resume_synth)
    except (OSError,ValueError,KeyError,RuntimeError,subprocess.CalledProcessError) as error:
        parser.exit(1,f"m2s: {error}\n")


if __name__ == "__main__":
    main()
