# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Implement the verified KV260 AXI core out of context with AMD Vivado."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from shutil import copyfile, which
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp
from zipfile import is_zipfile

from m2s.codegen_kv260 import DEVICE, LEGACY_SHARED_5M, SHARED_5M, compile_kv260_5m, compile_kv260_bpe, shared_5m_weight_hashes
from sim.kv260 import fingerprint, verify_kv260


ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT/"examples/kv260_transformer"
BUILD = ROOT/"build/kv260_transformer"
BATCH = ROOT/"hw/vivado/run_kv260_impl.tcl"
STAGED_EDIF = "m2s_kv260_top.edf"
PROFILES = ("shared_5m", "bpe")
PERIODS = (4, 5)
CLOCK_PERIODS = {250:4, 200:5, 150:6.668, 125:8, 110:9.092}
FALLBACK = {
    "shared_5m": "22,439 / 28,049 tokens/s at 200 / 250 MHz, cycle-projected",
    "bpe": "22,386 / 27,983 tokens/s at 200 / 250 MHz, cycle-projected",
}
REQUIRED_CHECKS = {
    "no_clock", "unconstrained_internal_endpoints", "no_input_delay", "no_output_delay",
    "partial_input_delay", "partial_output_delay", "multiple_clock", "loops", "latch_loops",
}
NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?"
BEGIN = "<!-- kv260-vivado:start -->"
END = "<!-- kv260-vivado:end -->"
LICENSE_ERROR = "Vivado Design Suite cannot be launched because a valid license was not found"


def clock_label(period):
    return round(1000/period)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def find_vivado(override=None):
    if override:
        candidate = Path(override).expanduser()
        if candidate.is_file():
            return candidate.resolve()
        if found := which(override):
            return Path(found).resolve()
        raise FileNotFoundError(f"Vivado launcher {override!r} was not found")
    if found := which("vivado") or which("vivado.bat"):
        return Path(found).resolve()
    roots = (Path("C:/Xilinx/Vivado"), Path("C:/AMDDesignTools")) if os.name == "nt" else ()
    candidates = [path for root in roots for pattern in ("*/bin/vivado.bat","*/Vivado/bin/vivado.bat")
                  for path in root.glob(pattern)]
    if candidates:
        return max(candidates,key=lambda path:next((tuple(map(int,part.split(".")))
                   for part in reversed(path.parts) if re.fullmatch(r"\d+(?:\.\d+)+",part)),()))
    raise FileNotFoundError("Vivado was not found in PATH or the standard Windows install directories. "
                            "Use a Vivado installation with K26 device support or set VIVADO to its launcher.")


def vivado_command(launcher, args):
    if os.name == "nt" and launcher.suffix.lower() in (".bat", ".cmd"):
        if any(char in str(launcher) for char in '%"\r\n'):
            raise ValueError("The Vivado batch launcher path contains unsupported cmd.exe characters")
        # Arguments name only staged paths. The outer quotes are consumed by cmd /s.
        shell = os.environ.get("COMSPEC", "cmd.exe")
        return f'"{shell}" /d /v:off /s /c ""{launcher}" {subprocess.list2cmdline(args)}"'
    return [str(launcher), *args]


def stage_verified_rtl(profile, staged, evidence_dir=None):
    weights = DEMO/profile/"weights.json"
    trajectory = DEMO/profile/"trajectory.json.gz"
    previous = BUILD/profile/"hybrid-2048" if profile == SHARED_5M else BUILD/profile
    cached = evidence_dir or BUILD/profile/"vivado/verified"
    if (cached/"verified.json").is_file():
        previous = cached
    def matches_generated(name, generated):
        archived = (previous/name).read_bytes().replace(b"\r\n",b"\n")
        if name == "rtl.json" and profile == SHARED_5M:
            legacy = f'"model_type": "{LEGACY_SHARED_5M}"'.encode("ascii")
            current = f'"model_type": "{SHARED_5M}"'.encode("ascii")
            archived = archived.replace(legacy,current,1)
        return archived == (generated/name).read_bytes().replace(b"\r\n",b"\n")

    # Generate separately so checking an in-place cache preserves its fingerprint.
    with TemporaryDirectory(prefix="m2s-kv260-rtl-") as directory:
        generated = Path(directory)/"rtl"
        if profile == SHARED_5M:
            compile_kv260_5m(read_json(weights),generated,"hybrid")
        else:
            compile_kv260_bpe(read_json(weights),generated)
        files = fingerprint(generated)
        try:
            old = read_json(previous/"verified.json")
            reusable = (old["trajectory_sha256"] == digest(trajectory) and old["rtl"] == fingerprint(previous)
                        and set(old["rtl"]) == set(files)
                        and all(matches_generated(name,generated) for name in files))
        except (FileNotFoundError, KeyError, ValueError):
            reusable = False
        staged.mkdir(parents=True,exist_ok=True)
        if reusable:
            if previous.resolve() != staged.resolve():
                for name in (*files,"verified.json"):
                    copyfile(previous/name,staged/name)
            proof = old
        else:
            for name in files:
                copyfile(generated/name,staged/name)
            proof = verify_kv260(staged,trajectory,workers=4)
    if proof["rtl"] != fingerprint(staged) or proof["trajectory_sha256"] != digest(trajectory):
        raise ValueError("Verilator evidence does not match the staged RTL and trajectory")
    return proof


def validate_saif(path, period):
    source = path.read_text(encoding="utf-8")
    units = {"fs":1e-6, "ps":1e-3, "ns":1, "us":1e3, "ms":1e6, "s":1e9}
    scale = re.search(r"\(TIMESCALE\s+(\d+)\s*(fs|ps|ns|us|ms|s)\s*\)",source)
    duration = re.search(r"\(DURATION\s+(\d+)\s*\)",source)
    counts = re.findall(r"\(clk\s+(?:\([^()]*\)\s*)*?\(TC\s+(\d+)\s*\)",source)
    if scale and duration and counts:
        elapsed = int(duration[1])*int(scale[1])*units[scale[2]]
        if any(int(count) >= 20 and abs(2*elapsed/period-int(count)) <= 2 for count in counts):
            return
    raise ValueError(f"{path} lacks a clk activity stream matching the {period:.3f} ns attempt")


def stage_vivado_saif(source, target):
    # Verilator omits the DESIGN header expected by Vivado's SAIF reader.
    header, duration, body = source.read_bytes().partition(b"(DURATION ")
    program = b'(PROGRAM_NAME "Verilator")'
    if not duration or program not in header or b"(DESIGN" in header:
        return
    header = header.replace(program,b'(DESIGN )\n(DATE "")\n(VENDOR "")\n'+program+b'\n(VERSION "")',1)
    header = re.sub(rb"(\(TIMESCALE\s+\d+)\s*([a-z]+\))",rb"\1 \2",header)
    pending = target.with_suffix(".pending")
    pending.write_bytes(header+duration+body)
    pending.replace(target)


def prepare_activity(profile, periods=PERIODS, prepared_dir=None):
    staged = prepared_dir or BUILD/profile/"vivado/verified"
    proof = stage_verified_rtl(profile,staged,prepared_dir)
    metadata = read_json(staged/"rtl.json")
    trajectory = DEMO/profile/"trajectory.json.gz"
    with gzip.open(trajectory,"rt",encoding="utf-8") as stream:
        task = json.load(stream)["tasks"][0]
    prefix = task["prompt_length"]
    frames = task["frames"][:prefix+15]
    (staged/"power_stimulus.txt").write_text(
        f"{len(frames)} {prefix}\n"+"".join(f"{frame['token']} {frame['next_token']}\n" for frame in frames),
        encoding="ascii")
    compiler = which("verilator")
    if compiler is None:
        raise FileNotFoundError("verilator was not found on PATH")
    top = metadata["top"]
    driver = ROOT/"sim/kv260_power.cpp"
    with TemporaryDirectory(prefix="m2s-kv260-power-") as objects:
        build = [compiler,"--cc","--exe","--build","-j","2","--output-groups","0","--output-split","6000",
                 "--trace-saif","--trace-depth","4","--timescale-override","1ps/1ps",
                 "--top-module",top,"--Mdir",objects,*metadata["sources"],str(driver)]
        with (staged/"power_verilator.log").open("w",encoding="utf-8") as log:
            subprocess.run(build,cwd=staged,stdout=log,stderr=subprocess.STDOUT,check=True)
        activities = {}
        for period in periods:
            output = staged/f"activity-{clock_label(period)}mhz.saif"
            replay = subprocess.run([str(Path(objects)/f"V{top}"),str(round(period*500)),
                                     str(metadata.get("boot_words",0)),output.name],
                                    cwd=staged,capture_output=True,text=True)
            if replay.returncode:
                raise ValueError(f"Verilator power replay exited with {replay.returncode}: {replay.stderr.strip()}")
            captured = len(frames)-prefix+1
            if replay.stdout.strip() != f"PASS {captured} captured decode replies":
                raise ValueError("Unexpected Verilator power replay reply count")
            print(f"{profile} {clock_label(period)} MHz: {replay.stdout.strip()}",flush=True)
            validate_saif(output,period)
            header = output.read_text(encoding="ascii")[:4096]
            scopes = re.findall(r"^\s*\(INSTANCE\s+(\S+)\s*$",header,re.MULTILINE)
            if scopes[:2] != ["TOP",top]:
                raise ValueError(f"Unexpected Verilator SAIF scope in {output}")
            activities[str(period)] = {"file":output.name,"sha256":digest(output),"scope":"/".join(scopes[:2])}
    manifest = staged/"power_activity.json"
    if manifest.is_file():
        prior = read_json(manifest)
        if (prior["rtl"] == proof["rtl"] and prior["trajectory_sha256"] == proof["trajectory_sha256"] and
                prior["decode_replies"] == captured):
            activities = prior["periods"] | activities
    pending = manifest.with_suffix(".pending")
    pending.write_text(json.dumps(
        {"rtl":proof["rtl"],"trajectory_sha256":proof["trajectory_sha256"],"decode_replies":captured,
         "periods":activities},indent=2)+"\n",encoding="utf-8")
    pending.replace(manifest)


def prepare_edif(profile, prepared_dir=None):
    from synth.kv260 import synthesize

    staged = prepared_dir or BUILD/profile/"vivado/verified"
    proof = stage_verified_rtl(profile,staged,prepared_dir)
    mapping = synthesize("bpe" if profile == "bpe" else "hybrid",build=staged)
    if mapping["rtl"] != proof["rtl"]:
        raise ValueError("Yosys mapping does not match verified RTL")
    with TemporaryDirectory(prefix="m2s-kv260-edif-") as directory:
        work = Path(directory)
        copyfile(staged/"mapped.json",work/"mapped.json")
        with (staged/"edif.log").open("w",encoding="utf-8") as log:
            subprocess.run(["yosys","-p","read_json mapped.json; delete t:$scopeinfo; "
                            "write_edif -pvector bra mapped.edif"],cwd=work,stdout=log,
                           stderr=subprocess.STDOUT,check=True)
        copyfile(work/"mapped.edif",staged/"mapped.edif")
    (staged/"edif.json").write_text(json.dumps(
        {"rtl":proof["rtl"],"yosys":mapping["yosys"],"sha256":digest(staged/"mapped.edif")},
        indent=2)+"\n",encoding="utf-8")
    print(f"{profile}: prepared Yosys EDIF from verified RTL",flush=True)


def parse_attempt(out, period, basis):
    data = dict(line.split("\t",1) for line in (out/"metrics.tsv").read_text().splitlines())
    if data["part"] != DEVICE or not math.isclose(float(data["period_ns"]),period):
        raise ValueError("Vivado reported a different part or period")
    timing = (out/"timing_summary.rpt").read_text(encoding="utf-8",errors="replace")
    util = (out/"utilization.rpt").read_text(encoding="utf-8",errors="replace")
    power = (out/"power.rpt").read_text(encoding="utf-8",errors="replace")
    header = re.search(r"^[ \t]*(WNS\(ns\)[^\r\n]+WPWS\(ns\)[^\r\n]*)\n[ \t\n-]+\n([^\r\n]+)",timing,re.MULTILINE)
    watts = re.search(rf"^\s*\|\s*Total On.Chip Power \(W\)\s*\|\s*({NUMBER})\s*\|",power,re.MULTILINE)
    sites = re.search(r"^\s*\|\s*CLB LUTs\*?\s*\|\s*([\d,]+)\s*\|",util,re.MULTILINE)
    if not (header and watts and sites):
        raise ValueError(f"Missing timing, utilization, or power summary in {out}")
    columns = dict(zip(re.split(r"\s{2,}",header[1].strip()),header[2].split(),strict=True))
    wns, whs, wpws, total_power = (float(data["wns_ns"]),float(data["whs_ns"]),
                                    float(columns["WPWS(ns)"]),float(watts[1]))
    if not all(map(math.isfinite,(wns,whs,wpws,total_power))) or total_power <= 0:
        raise ValueError(f"Invalid Vivado timing or power values in {out}")
    checks = {check:int(count) for check,count in re.findall(r"checking\s+(\w+)\s+\((\d+)\)",timing)}
    if not REQUIRED_CHECKS <= checks.keys():
        raise ValueError(f"Missing timing coverage checks in {out}")
    route = (out/"route_status.rpt").read_text(encoding="utf-8",errors="replace")
    totals = dict((label,int(value.replace(",",""))) for label,value in re.findall(
        r"# of (routable nets|fully routed nets|nets with routing errors)\.*\s*:\s*([\d,]+)",route))
    boundary_only = (data.get("internal_route_gaps") == "0" and int(data.get("route_gaps",0)) > 0 and
                     totals.get("fully routed nets",0) > 0 and
                     totals["fully routed nets"] == totals.get("routable nets") and
                     totals.get("nets with routing errors") == 0)
    fully_routed = (data["fully_routed"] == "1" or boundary_only) and data["routing_errors"] == "0"
    # Vivado rounds summary values, so a printed -0.000 can still fail a check.
    slack_columns = (columns["WNS(ns)"],columns["WHS(ns)"],columns["WPWS(ns)"])
    failing = tuple(int(columns[f"{kind} Failing Endpoints"]) for kind in ("TNS","THS","TPWS"))
    hold_and_pulse_ok = (fully_routed and all(checks[name] == 0 for name in REQUIRED_CHECKS)
                         and min(whs,wpws) >= 0 and not any(failing[1:])
                         and not any(value.startswith("-") for value in slack_columns[1:]))
    closed = hold_and_pulse_ok and wns >= 0 and not failing[0] and not slack_columns[0].startswith("-")
    requirement = re.search(rf"^\s*Path Type:\s*(?:Setup|Max)\b[^\n]*\n\s*Requirement:\s*({NUMBER})ns",
                            timing,re.MULTILINE)
    limit = (1000/(period-wns) if hold_and_pulse_ok and requirement and
             math.isclose(float(requirement[1]),period) and wns < period else None)
    resources = {name:int(data[name]) for name in ("lut6","lut6_2","ff","dsp48e2","bram36","bram18","uram288")}
    resources.update(clb_luts=int(sites[1].replace(",","")),bram36_equivalent=resources["bram36"]+resources["bram18"]/2)
    matched = None
    log = (out/"vivado.log").read_text(encoding="utf-8",errors="replace")
    if data["activity"] == "saif":
        coverage = re.findall(r"Design nets matched\s*=\s*([\d,]+)\s+of\s+([\d,]+)",log)
        if coverage:
            matched = [int(value.replace(",","")) for value in coverage[-1]]
        if not matched or not 0 < matched[0] <= matched[1]:
            raise ValueError(f"Vivado did not report any matched SAIF design nets in {out}")
    clock = clock_label(period)
    rate = (1000/period)*1e6*basis["tokens"]/basis["cycles"] if closed else None
    limit_rate = limit*1e6*basis["tokens"]/basis["cycles"] if limit is not None else None
    seed = out/"placement_seed_mhz.txt"
    directives = dict(re.findall(r"^Command: (opt_design|place_design|phys_opt_design|route_design) "
                                 r"(-control_set_merge[^\r\n]*|-directive \w+(?: -no_psip)?|-hold_fix)",log,re.MULTILINE))
    result = {"vivado":data["vivado"],"period_ns":period,"clock_mhz":clock,"closed":closed,
            "clock_source":data["clock_source"],"fully_routed":fully_routed,"timing_checks":checks,
            "wns_ns":wns,"whs_ns":whs,"wpws_ns":wpws,"resources":resources,
            "activity":data["activity"],"saif_matched_nets":matched,"power_w":total_power,
            "placement_seed_mhz":int(seed.read_text()) if seed.is_file() else None,"directives":directives,
            "tokens_per_sec":rate,"tokens_per_joule":rate/total_power if rate is not None else None,
            "setup_limit_mhz":limit,"setup_limit_tokens_per_sec":limit_rate,
            "setup_limit_tokens_per_joule":limit_rate/total_power if limit_rate is not None else None}
    core_path = out/"core_timing.tsv"
    if core_path.is_file():
        paths = dict(line.split("\t",1) for line in core_path.read_text().splitlines())
        setup_slack,hold_slack = (float(paths[key]) for key in ("setup_slack_ns","hold_slack_ns"))
        core_hold_ok = (fully_routed and all(checks[name] == 0 for name in REQUIRED_CHECKS)
                        and wpws >= 0 and not failing[2] and not slack_columns[2].startswith("-")
                        and hold_slack >= 0 and not paths["hold_slack_ns"].startswith("-"))
        core_closed = core_hold_ok and setup_slack >= 0 and not paths["setup_slack_ns"].startswith("-")
        core_limit = (1000/(period-setup_slack) if core_hold_ok and setup_slack < period and
                      math.isclose(float(paths["setup_requirement_ns"]),period) else None)
        core_rate = (1000/period)*1e6*basis["tokens"]/basis["cycles"] if core_closed else None
        result["core_timing"] = {"closed":core_closed,"wns_ns":setup_slack,"whs_ns":hold_slack,
                                 "setup_limit_mhz":core_limit,"tokens_per_sec":core_rate,
                                 "tokens_per_joule":core_rate/total_power if core_rate is not None else None}
    return result


def run_profile(profile, launcher, saifs, scope, *, use_edif=False, resume=None, periods=PERIODS,
                packing_seed=None, prepared_dir=None):
    out = BUILD/profile/"vivado"
    out.mkdir(parents=True,exist_ok=True)
    if resume:
        if not resume.startswith("run-") or Path(resume).name != resume:
            raise ValueError("Expected a staged run directory name")
        run = out/resume
    else:
        run = Path(mkdtemp(prefix="run-",dir=out))
    staged = run/"rtl"
    if resume:
        proof = read_json(staged/"verified.json")
        with TemporaryDirectory(prefix="m2s-kv260-resume-") as directory:
            current = stage_verified_rtl(profile,Path(directory)/"rtl",prepared_dir)
        if proof != current or fingerprint(staged) != proof["rtl"]:
            raise ValueError("Staged run does not match the current verified inputs")
        use_edif = (staged/"sources.txt").read_text(encoding="ascii").strip() == STAGED_EDIF
    else:
        proof = stage_verified_rtl(profile,staged,prepared_dir)
    metadata = read_json(staged/"rtl.json")
    copyfile(BATCH,staged/BATCH.name)
    prepared = prepared_dir or out/"verified"
    edif = None
    sources = metadata["sources"]
    if use_edif:
        edif = read_json(prepared/"edif.json")
        netlist = prepared/"mapped.edif"
        if edif["rtl"] != proof["rtl"] or digest(netlist) != edif["sha256"]:
            raise ValueError("Yosys EDIF does not match verified RTL. Rerun --prepare-edif.")
        if resume:
            if digest(staged/STAGED_EDIF) != edif["sha256"]:
                raise ValueError("Staged EDIF differs from the prepared netlist")
        else:
            copyfile(netlist,staged/STAGED_EDIF)
        sources = [STAGED_EDIF]
    (staged/"sources.txt").write_text("\n".join(sources)+"\n",encoding="ascii")
    basis = ({"label":"96-position context sweep","tokens":proof["context_cycles"]["tokens"],
               "cycles":proof["context_cycles"]["total"]} if profile == "shared_5m" else
             {"label":"held-out decode after prefill","tokens":proof["completion_tokens"],
              "cycles":proof["completion_cycles"]})
    if min(basis["cycles"],basis["tokens"],proof["frames"],proof["logits"]) <= 0:
        raise ValueError("Expected a nonempty cycle-count and parity benchmark")
    activity_manifest = prepared/"power_activity.json"
    activity_proof = read_json(activity_manifest) if activity_manifest.is_file() else None
    if activity_proof and (activity_proof["rtl"] != proof["rtl"] or
                           activity_proof["trajectory_sha256"] != proof["trajectory_sha256"]):
        raise ValueError(f"Prepared SAIF in {prepared} is stale. Rerun --prepare-only.")
    checkpoint_seed = None
    if packing_seed:
        if not packing_seed.startswith("run-") or Path(packing_seed).name != packing_seed:
            raise ValueError("Expected a staged run directory name for the original 200 MHz checkpoint")
        origin = out/packing_seed
        checkpoint_seed = origin/"200mhz/preplace.dcp"
        if (read_json(origin/"rtl/verified.json") != proof or fingerprint(origin/"rtl") != proof["rtl"] or
                digest(origin/"rtl"/STAGED_EDIF) != edif["sha256"] or not is_zipfile(checkpoint_seed)):
            raise ValueError("Packing seed must be the original pre-placement checkpoint from the verified EDIF")
    attempts = []
    failures = []
    pending_clocks = []
    launch_error = None
    implementation_error = None
    def save_result(pending_clock=None):
        closure = max((item for item in attempts if item["closed"]),
                      key=lambda item:item["clock_mhz"],default=None)
        result = {"profile":profile,"device":DEVICE,"run":run.name,"basis":basis,
                  "weights_sha256":digest(DEMO/profile/"weights.json"),"trajectory_sha256":proof["trajectory_sha256"],
                  "rtl":proof["rtl"],"token_replies":proof["frames"],"logits":proof["logits"],
                  "launch_error":launch_error,"implementation_error":implementation_error,
                  "power_decode_replies":activity_proof["decode_replies"] if activity_proof else None,
                  "edif":edif,"attempts":attempts,"target_clocks_mhz":list(map(clock_label,periods)),
                  "pending_clock_mhz":pending_clock,
                  "pending_clocks_mhz":pending_clocks,"failures":failures,"packing_seed":packing_seed,
                  "closed_fmax_mhz":closure["clock_mhz"] if closure else None}
        pending = run/"results.json"
        pending.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        pending.replace(out/"results.json")
        return result

    def run_attempt(period):
        target = clock_label(period)
        attempt = run/f"{target}mhz"
        attempt.mkdir(exist_ok=bool(resume))
        activity = saifs.get(period)
        activity_scope = scope
        if not activity and activity_proof:
            prepared_saif = activity_proof["periods"].get(str(period))
            if prepared_saif is None:
                raise ValueError(f"Missing prepared SAIF at {target} MHz. Rerun --prepare-only for that clock.")
            activity = prepared/prepared_saif["file"]
            if digest(activity) != prepared_saif["sha256"]:
                raise ValueError(f"Prepared SAIF changed: {activity}")
            activity_scope = prepared_saif["scope"]
        if activity:
            validate_saif(activity,period)
            staged_saif = attempt/"activity.saif"
            scope_file = attempt/"saif_scope.txt"
            if resume and staged_saif.exists():
                if digest(staged_saif) != digest(activity) or scope_file.read_text().strip() != activity_scope:
                    raise ValueError(f"Staged SAIF does not match the requested trace in {attempt}")
            else:
                copyfile(activity,staged_saif)
                scope_file.write_text(activity_scope+"\n",encoding="utf-8")
            stage_vivado_saif(staged_saif,attempt/"activity.vivado.saif")
        if resume and (attempt/"metrics.tsv").is_file():
            measured = parse_attempt(attempt,period,basis)
            return {**measured,"directory":attempt.name},None,None
        cwd = staged
        env = None
        if checkpoint_seed:
            cwd = attempt/"work"
            cwd.mkdir(exist_ok=bool(resume))
            env = {**os.environ,"M2S_KV260_PACKING_PASS":"1"}
        script = Path(os.path.relpath(staged/BATCH.name,cwd)).as_posix()
        manifest = Path(os.path.relpath(staged/"sources.txt",cwd)).as_posix()
        destination = Path(os.path.relpath(attempt,cwd)).as_posix()
        args = ["-mode","batch","-nojournal","-nolog","-source",script,"-tclargs",
                f"{period:.3f}",manifest,destination]
        saved = ("routed.dcp","placed.dcp","packed.dcp","preplace.dcp") if resume else ()
        checkpoint = next((attempt/name for name in saved if is_zipfile(attempt/name)),checkpoint_seed)
        if period == 5 and checkpoint is None:
            checkpoint = next((run/"250mhz"/name for name in ("routed.dcp","placed.dcp")
                               if is_zipfile(run/"250mhz"/name)),None)
        if period == CLOCK_PERIODS[150] and checkpoint is None and is_zipfile(run/"200mhz/placed.dcp"):
            checkpoint = run/"200mhz/placed.dcp"
        if checkpoint:
            args.append(Path(os.path.relpath(checkpoint,cwd)).as_posix())
        log = attempt/"vivado.log"
        print(f"{profile}: implementing {target} MHz ({log.relative_to(ROOT)})",flush=True)
        log_start = log.stat().st_size if resume and log.exists() else 0
        with log.open("ab" if resume else "wb") as stream:
            result = subprocess.run(vivado_command(launcher,args),cwd=cwd,env=env,stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:
            with log.open("rb") as stream:
                stream.seek(log_start)
                details = stream.read().decode("utf-8",errors="replace")
            if LICENSE_ERROR in details:
                return None,{"directory":attempt.name,"exit_code":result.returncode},None
            fits = re.findall(r"\[DRC UTLZ-1\] Resource utilization: (.+?) over-utilized.*?"
                              r"requires ([\d,]+).*?only ([\d,]+) compatible sites",details)
            packing = re.search(r"([\d,]+) CLBs are available, however, the unplaced instances require ([\d,]+) CLBs",details)
            if packing:
                fits.append(("Compatible CLBs",packing[2],packing[1]))
            return None,None,{"directory":attempt.name,"exit_code":result.returncode,"fit_errors":fits}
        measured = parse_attempt(attempt,period,basis)
        return {**measured,"directory":attempt.name},None,None

    if packing_seed:
        pending_clocks.extend(map(clock_label,periods))
        save_result()
        publish(profile)
        with ThreadPoolExecutor(max_workers=len(periods)) as pool:
            jobs = {pool.submit(run_attempt,period):clock_label(period) for period in periods}
            for job in as_completed(jobs):
                target = jobs[job]
                pending_clocks.remove(target)
                try:
                    measured,license_failure,impl_failure = job.result()
                    if measured:
                        attempts.append(measured)
                    else:
                        failures.append({**(license_failure or impl_failure),"license":bool(license_failure)})
                except (ValueError, RuntimeError, OSError, KeyError) as error:
                    failures.append({"directory":f"{target}mhz","error":str(error)})
                save_result()
                publish(profile)
        return save_result()

    for period in periods:
        if period == CLOCK_PERIODS[150] and attempts and attempts[-1]["whs_ns"] >= 0:
            break
        save_result(pending_clock=clock_label(period))
        publish(profile)
        measured,launch_error,implementation_error = run_attempt(period)
        if not measured:
            break
        attempts.append(measured)
        if measured["closed"]:
            break

    return save_result()


def recorded_result(profile):
    root = BUILD/profile/"vivado"
    path = root/"results.json"
    if not path.is_file():
        return None
    result = read_json(path)
    weights = DEMO/profile/"weights.json"
    profiles = {profile,LEGACY_SHARED_5M} if profile == SHARED_5M else {profile}
    weight_hashes = shared_5m_weight_hashes(weights.read_bytes()) if profile == SHARED_5M else {digest(weights)}
    if (result["device"] != DEVICE or result["profile"] not in profiles or
            result["weights_sha256"] not in weight_hashes or
            result["trajectory_sha256"] != digest(DEMO/profile/"trajectory.json.gz")):
        return None
    run = result["run"]
    if not run.startswith("run-") or Path(run).name != run:
        raise ValueError("Invalid staged Vivado run directory")
    staged = root/run/"rtl"
    proof = read_json(staged/"verified.json")
    if (result["rtl"] != proof["rtl"] or proof["rtl"] != fingerprint(staged) or
            result["trajectory_sha256"] != proof["trajectory_sha256"]):
        return None
    if (edif := result.get("edif")) and (edif["rtl"] != proof["rtl"] or
                                         edif["sha256"] != digest(staged/STAGED_EDIF)):
        return None
    return result


def estimated_power_scope(attempt):
    if attempt["activity"] != "saif":
        return "vectorless estimated on-chip core power"
    matched = attempt.get("saif_matched_nets")
    coverage = f" ({matched[0]/matched[1]:.1%} net toggle coverage)" if matched and matched[1] else ""
    return f"estimated on-chip SAIF core power{coverage}"


def render_section(profile, report_path):
    result = recorded_result(profile)
    if result is None:
        return "\n".join((BEGIN,"## Vivado post-route timing","",
                          "This checkpoint is awaiting a routed Vivado result. The open-source numbers below are cycle projections.",END))
    parity = f"Verilator matched {result['token_replies']:,} token replies and {result['logits']:,} logits for the staged RTL."
    launch_error = result.get("launch_error")
    implementation_error = result.get("implementation_error")
    blocked = launch_error or implementation_error
    if not result["attempts"] and (pending := result.get("pending_clock_mhz")):
        log = BUILD/profile/"vivado"/result["run"]/f"{pending}mhz"/"vivado.log"
        relative = Path(os.path.relpath(log,report_path.parent)).as_posix()
        return "\n".join((BEGIN,"## Vivado post-route timing","",parity,"",
                          f"The {pending} MHz implementation is in progress. [Batch log]({relative})",END))
    if blocked and not result["attempts"]:
        log = BUILD/profile/"vivado"/result["run"]/blocked["directory"]/"vivado.log"
        relative = Path(os.path.relpath(log,report_path.parent)).as_posix()
        activity = (f" Verilator captured {result['power_decode_replies']} decode replies for each clock-specific SAIF."
                    if result["power_decode_replies"] else "")
        failure = "during batch license checkout" if launch_error else f"during {blocked['directory'][:-3]} MHz implementation"
        resources = [f"- {resource} required {int(used.replace(',','')):,} of {int(cap.replace(',','')):,} available sites."
                     for resource,used,cap in blocked.get("fit_errors",[])]
        return "\n".join((BEGIN,"## Vivado post-route timing","",parity+activity,"",
                          f"Vivado exited with code {blocked['exit_code']} {failure}. "
                          f"Post-route timing, utilization, and power are unavailable for this attempt. [Batch log]({relative})",
                          "",*resources,END))
    lines = [BEGIN,"## Vivado post-route timing and Verilator parity","",
             parity,
             "The Vivado flow uses out-of-context AXI core constraints with synchronous ports and zero external I/O delay.","",
             "| Checked clock | Full OOC timing | WNS (ns) | WHS (ns) | WPWS (ns) | CLB LUT sites | LUT6 / LUT6_2 | FF | DSP48E2 | BRAM36 cells / equivalents | URAM288 | Estimated on-chip W | Calculated tokens/s | Estimated tokens/J |",
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    if edif := result.get("edif"):
        lines[4] += f" Synthesis used `{edif['yosys']}` and native Windows Vivado implemented the EDIF netlist."
    if result.get("packing_seed"):
        lines[4] += (" Independent 150 MHz and 200 MHz placements started from the original optimized netlist. "
                     "Both used `ExploreArea`. The 200 MHz run selectively remapped enables in small control sets.")
    for attempt in result["attempts"]:
        stats = attempt["resources"]
        status = "Closed" if attempt["closed"] else "Open"
        rate = f"{attempt['tokens_per_sec']:,.0f}" if attempt["closed"] else "—"
        efficiency = f"{attempt['tokens_per_joule']:,.0f}" if attempt["closed"] else "—"
        lines.append(f"| {attempt['clock_mhz']:g} MHz | {status} | {attempt['wns_ns']:.3f} | {attempt['whs_ns']:.3f} | "
                     f"{attempt['wpws_ns']:.3f} | {stats['clb_luts']:,} | {stats['lut6']:,} / {stats['lut6_2']:,} | "
                     f"{stats['ff']:,} | {stats['dsp48e2']:,} | {stats['bram36']} / {stats['bram36_equivalent']:g} | {stats['uram288']} | "
                     f"{attempt['power_w']:.3f} ({attempt['activity']}) | {rate} | {efficiency} |")
    basis = result["basis"]
    lines.extend(["",f"Rates use {basis['cycles']:,} Verilator cycles over {basis['tokens']:,} tokens in the "
                  f"{basis['label']}. Clock rates come from static timing checks on the routed OOC design. "
                  "Power and energy efficiency are on-chip estimates.",""])
    if any(attempt["activity"] == "saif" for attempt in result["attempts"]):
        if tokens := result.get("power_decode_replies"):
            lines.extend([f"Each archived SAIF trace covers {tokens} decode replies after initialization and prompt prefill.",""])
        lines.extend(["Vivado estimated switching activity for nets outside the SAIF mapping.",""])
    if result.get("packing_seed"):
        directory = BUILD/profile/"vivado"/result["run"]/"200mhz"
        audit = directory/"control_set_remap.tsv"
        if audit.is_file():
            relative = Path(os.path.relpath(directory,report_path.parent)).as_posix()
            lines.extend([f"[Selective remap audit]({relative}/control_set_remap.tsv) · "
                          f"[Control sets before remap]({relative}/control_sets_before.rpt)",""])
    for attempt in result["attempts"]:
        directory = BUILD/profile/"vivado"/result["run"]/attempt["directory"]
        relative = Path(os.path.relpath(directory,report_path.parent)).as_posix()
        matched = attempt.get("saif_matched_nets")
        saif_link = (f" · [SAIF unmatched nets]({relative}/saif_mapping.rpt), "
                     f"{matched[0]:,} of {matched[1]:,} design nets matched ({matched[0]/matched[1]:.1%})"
                     if matched else "")
        reused = attempt.get("placement_seed_mhz") if not result.get("packing_seed") else None
        placement = f" Routing started from the {reused} MHz placement." if reused else ""
        route_seed = directory/"routing_seed_mhz.txt"
        if route_seed.is_file():
            placement = f" Static timing and power were rechecked on the {int(route_seed.read_text())} MHz route."
        directives = " and ".join(f"`{command} {directive}`"
                                  for command,directive in attempt.get("directives",{}).items())
        strategy = f" Used {directives}." if directives else ""
        lines.append(f"Vivado {attempt['vivado']} at {attempt['clock_mhz']:g} MHz.{placement}{strategy} "
                     f"[Timing]({relative}/timing_summary.rpt) · [Utilization]({relative}/utilization.rpt) · "
                     f"[Power]({relative}/power.rpt) · [Route status]({relative}/route_status.rpt){saif_link}")
        if attempt.get("activity") == "saif":
            lines.append(f"Power annotation clock was {1e9/attempt['period_ns']:,.0f} Hz "
                         f"({attempt['period_ns']:.3f} ns period).")
        if pairs := attempt.get("packed_lut_pairs"):
            lines.append(f"This attempt combined {pairs:,} pairs of LUTs into dual-output sites. "
                         f"[Truth-table packing audit]({relative}/lut_pack_audit.json)")
        if limit := attempt.get("setup_limit_mhz"):
            lines.extend(["",f"Post-route OOC setup-derived Fmax is {limit:.3f} MHz ({limit*1e6:,.0f} Hz), "
                          f"calculated from the checked period and setup slack "
                          f"(`1000 / ({attempt['period_ns']:.3f} - ({attempt['wns_ns']:.3f}))`). "
                          f"This yields an extrapolated {attempt['setup_limit_tokens_per_sec']:,.0f} tokens/s "
                          "from Verilator cycles at the setup-derived frequency.",""])
        if core := attempt.get("core_timing"):
            outcome = "closed" if core["closed"] else "open"
            lines.append(f"At {attempt['clock_mhz']:g} MHz, post-route internal fabric timing is {outcome} "
                         f"(OOC core, not yet on-board), with {core['wns_ns']:+.3f} ns setup and "
                         f"{core['whs_ns']:+.3f} ns hold. Internal hold slack is provisional pending PS–PL "
                         "wrapper integration. Separate AXI path groups retain the zero-delay I/O model. "
                         f"The full OOC check reports {attempt['whs_ns']:+.3f} ns hold slack. "
                         f"[Internal timing]({relative}/core_timing.rpt)")
            if core["closed"]:
                lines.append(f"Verilator cycles and the checked core clock give {core['tokens_per_sec']:,.0f} tokens/s. "
                             f"At {attempt['power_w']:.3f} W of {estimated_power_scope(attempt)}, "
                             f"the calculated efficiency is {core['tokens_per_joule']:,.0f} tokens/J.")
                if core_limit := core["setup_limit_mhz"]:
                    lines.append(f"Setup-derived core Fmax is {core_limit:.3f} MHz "
                                 f"({core_limit*1e6:,.0f} Hz), calculated from the checked period "
                                 f"and worst internal setup slack. The timing-checked point is {attempt['clock_mhz']:g} MHz.")
    if blocked:
        log = BUILD/profile/"vivado"/result["run"]/blocked["directory"]/"vivado.log"
        relative = Path(os.path.relpath(log,report_path.parent)).as_posix()
        lines.append(f"The {blocked['directory'][:-3]} MHz attempt exited with status {blocked['exit_code']}. [Batch log]({relative})")
    if pending := result.get("pending_clock_mhz"):
        lines.append(f"The {pending} MHz fallback is pending.")
    for pending in result.get("pending_clocks_mhz",[]):
        log = BUILD/profile/"vivado"/result["run"]/f"{pending}mhz"/"vivado.log"
        relative = Path(os.path.relpath(log,report_path.parent)).as_posix()
        lines.append(f"The {pending} MHz implementation is in progress. [Batch log]({relative})")
    for failure in result.get("failures",[]):
        log = BUILD/profile/"vivado"/result["run"]/failure["directory"]/"vivado.log"
        relative = Path(os.path.relpath(log,report_path.parent)).as_posix()
        reason = failure.get("error") or f"Vivado exited with status {failure['exit_code']}"
        resources = " ".join(f"{name} required {int(used.replace(',','')):,} of {int(cap.replace(',','')):,} available sites."
                             for name,used,cap in failure.get("fit_errors",[]))
        lines.append(f"{failure['directory'][:-3]} MHz failed. {reason}. {resources} [Batch log]({relative})")
    return "\n".join([*lines,"",END])


def publish(profile):
    report = BUILD/("shared_5m/benchmark.md" if profile == "shared_5m" else "benchmark.md")
    section = render_section(profile,report)
    text = report.read_text(encoding="utf-8") if report.is_file() else "# KV260 benchmark\n"
    block = re.compile(re.escape(BEGIN)+r".*?"+re.escape(END),re.DOTALL)
    if block.search(text):
        text = block.sub(lambda _:section,text,count=1)
    else:
        heading,_,body = text.partition("\n")
        text = f"{heading}\n\n{section}\n\n{body.lstrip()}"
    report.write_text(text.rstrip()+"\n",encoding="utf-8")

    result = recorded_result(profile)
    closed = max((attempt for attempt in result["attempts"] if attempt["closed"]),
                 key=lambda attempt:attempt["clock_mhz"],default=None) if result else None
    core_closed = max((attempt for attempt in result["attempts"] if attempt.get("core_timing",{}).get("closed")),
                      key=lambda attempt:attempt["clock_mhz"],default=None) if result else None
    limit = max((attempt for attempt in result["attempts"] if attempt.get("setup_limit_mhz")),
                key=lambda attempt:attempt["setup_limit_mhz"],default=None) if result else None
    projection = FALLBACK[profile]
    if result:
        basis = result["basis"]
        clocks = tuple(result.get("target_clocks_mhz") or
                       ((150,200) if result.get("packing_seed") else (200,250)))
        if (125 in result.get("pending_clocks_mhz",[]) or
                any(attempt["clock_mhz"] == 125 for attempt in result["attempts"])) and 125 not in clocks:
            clocks = (125,*clocks)
        rates = (f"{clock*1e6*basis['tokens']/basis['cycles']:,.0f}" for clock in clocks)
        projection = " / ".join(rates)+f" tokens/s at {' / '.join(map(str,clocks))} MHz, cycle-projected"
    rate = (f"**{closed['tokens_per_sec']:,.0f} tokens/s calculated at {closed['clock_mhz']:g} MHz**. "
            f"Post-route OOC timing closed (not yet on-board), with WNS {closed['wns_ns']:+.3f} ns "
            f"and WHS {closed['whs_ns']:+.3f} ns. {closed['power_w']:.3f} W of "
            f"{estimated_power_scope(closed)} gives {closed['tokens_per_joule']:,.0f} tokens/J"
            if closed else projection)
    if closed and limit:
        rate += f". Setup-derived Fmax {limit['setup_limit_mhz']:.3f} MHz"
    elif not closed and core_closed:
        core = core_closed["core_timing"]
        rate = (f"**{core['tokens_per_sec']:,.0f} tokens/s calculated at {core_closed['clock_mhz']:g} MHz**. "
                f"Post-route internal fabric closed (OOC core, not yet on-board), "
                f"with {core['wns_ns']:+.3f} ns setup and {core['whs_ns']:+.3f} ns hold. "
                "Internal hold is provisional pending PS–PL wrapper integration. "
                f"AXI boundary hold remains open at {core_closed['whs_ns']:+.3f} ns. "
                f"{core_closed['power_w']:.3f} W of {estimated_power_scope(core_closed)} "
                f"gives {core['tokens_per_joule']:,.0f} tokens/J")
        if core["setup_limit_mhz"]:
            rate += f". Setup-derived core Fmax {core['setup_limit_mhz']:.3f} MHz"
    elif limit:
        rate = (f"{limit['setup_limit_tokens_per_sec']:,.0f} tokens/s extrapolated from Verilator cycles "
                f"at a {limit['setup_limit_mhz']:.3f} MHz setup-derived OOC limit "
                f"(WNS {limit['wns_ns']:+.3f} ns and WHS {limit['whs_ns']:+.3f} ns "
                f"at the {limit['clock_mhz']:g} MHz check)")
    elif result and result.get("launch_error"):
        rate += ". Vivado license checkout blocked"
    elif result and result.get("implementation_error"):
        fits = result["implementation_error"]["fit_errors"]
        packing = next(((used,capacity) for resource,used,capacity in fits if resource == "Compatible CLBs"),None)
        if packing:
            rate += f". Vivado placement required {int(packing[0].replace(',','')):,} of {int(packing[1].replace(',','')):,} available compatible CLBs"
        else:
            rate += ". Vivado resource fit failed" if fits else ". Vivado implementation failed"
    elif result and result["attempts"] and not closed:
        slack = " / ".join(f"{attempt['wns_ns']:+.3f} ns at {attempt['clock_mhz']:g} MHz"
                           for attempt in result["attempts"])
        rate += f". Vivado timing open (WNS {slack})"
        if pending := result.get("pending_clock_mhz"):
            rate += f". {pending} MHz check pending"
    elif result and (pending := result.get("pending_clock_mhz")):
        rate += f". Vivado implementation in progress at {pending} MHz"
    if result and (pending_clocks := result.get("pending_clocks_mhz")):
        rate += f". Vivado in progress at {' / '.join(map(str,pending_clocks))} MHz"
    if result and (failures := result.get("failures")):
        rate += f". Vivado failed at {' / '.join(failure['directory'][:-3] for failure in failures)} MHz"
    readme = ROOT/"README.md"
    begin, end = f"<!-- kv260-vivado:{profile} -->", f"<!-- /kv260-vivado:{profile} -->"
    text = readme.read_text(encoding="utf-8")
    text = re.sub(re.escape(begin)+r".*?"+re.escape(end),lambda _:f"{begin}{rate}{end}",text,count=1)
    readme.write_text(text,encoding="utf-8")
    print(f"{profile}: {rate}",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile",choices=(*PROFILES,"all"),default=PROFILES[0])
    parser.add_argument("--vivado",default=os.environ.get("VIVADO"))
    parser.add_argument("--clock-mhz",type=int,choices=sorted(CLOCK_PERIODS),
                        help="Run a single clock instead of the 250 MHz and 200 MHz sequence")
    parser.add_argument("--hold-fallback",action="store_true",
                        help="At 200 MHz, reroute once at 150 MHz if post-route hold slack is negative")
    parser.add_argument("--packing-sweep",metavar="RUN",
                        help="Start separate 150 MHz and 200 MHz runs from RUN's original optimized 200 MHz checkpoint")
    parser.add_argument("--prepared-dir",type=Path,
                        help="Use verified RTL, mapped EDIF, and SAIF from this build directory")
    parser.add_argument("--saif-250",type=Path,help="Activity from the selected RTL at a 4 ns period")
    parser.add_argument("--saif-200",type=Path,help="Activity from the selected RTL at a 5 ns period")
    parser.add_argument("--saif-strip-path",default="kv260_tb/dut")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only",action="store_true",help="Replay parity and capture SAIF without Vivado")
    mode.add_argument("--prepare-edif",action="store_true",help="Synthesize verified RTL to Yosys EDIF without Vivado")
    mode.add_argument("--use-edif",action="store_true",help="Implement the prepared Yosys EDIF in Vivado")
    mode.add_argument("--resume",metavar="RUN",help="Resume a staged run by its directory name")
    args = parser.parse_args()
    prepared_dir = args.prepared_dir.resolve() if args.prepared_dir else None
    if prepared_dir and args.profile == "all":
        parser.error("--prepared-dir needs a single profile")
    if args.packing_sweep and (args.profile == "all" or args.clock_mhz or args.hold_fallback or
                               args.prepare_only or args.prepare_edif):
        parser.error("--packing-sweep needs a single profile and selects both clocks")
    if args.hold_fallback and args.clock_mhz != 200:
        parser.error("--hold-fallback requires --clock-mhz 200")
    periods = (CLOCK_PERIODS[args.clock_mhz],) if args.clock_mhz else PERIODS
    if args.hold_fallback:
        periods += (CLOCK_PERIODS[150],)
    if args.packing_sweep:
        periods = CLOCK_PERIODS[150],CLOCK_PERIODS[200]
    saifs = {4:args.saif_250,5:args.saif_200}
    if args.profile == "all" and any(saifs.values()):
        parser.error("Use a single profile with checkpoint-specific SAIF activity")
    if args.profile == "all" and args.resume:
        parser.error("Use a single profile when resuming a staged run")
    if not (args.prepare_only or args.prepare_edif):
        try:
            launcher = find_vivado(args.vivado)
        except FileNotFoundError as error:
            parser.exit(2,f"{error}\n")
    closed = True
    for profile in PROFILES if args.profile == "all" else (args.profile,):
        try:
            if args.prepare_only:
                prepare_activity(profile,periods,prepared_dir)
                continue
            if args.prepare_edif:
                prepare_edif(profile,prepared_dir)
                continue
            result = run_profile(profile,launcher,saifs,args.saif_strip_path,
                                 use_edif=args.use_edif or bool(args.packing_sweep),
                                 resume=args.resume,periods=periods,packing_seed=args.packing_sweep,
                                 prepared_dir=prepared_dir)
            publish(profile)
            closed &= result["closed_fmax_mhz"] is not None
        except (ValueError, RuntimeError, OSError, KeyError, subprocess.CalledProcessError) as error:
            print(f"{profile}: {error}",file=sys.stderr)
            closed = False
    return 0 if closed else 1


if __name__ == "__main__":
    sys.exit(main())
