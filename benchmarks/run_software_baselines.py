# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Benchmark the frozen shared_5m KV260 replay with batch-one software decode."""

import argparse
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from shutil import which
from statistics import mean, median
from time import perf_counter_ns
import traceback

import torch

from scripts.baseline_cpu import CachedTransformer, ROOT, clamp8, read_json


FIXTURE = ROOT / "examples/kv260_transformer/shared_5m"
REPORT = ROOT / "reports/baselines/shared_5m_software_baselines"
THREADS = (1, 4, 8)


class PackedLinear:
    def __init__(self, library, threads, model):
        self.matvec = ctypes.CDLL(str(library)).m2s_matvec
        self.matvec.argtypes = (ctypes.c_void_p,) * 3 + (ctypes.c_int,) * 3
        self.matvec.restype = None
        self.threads = threads
        self.weights = {}
        bits = 1 << torch.arange(16, dtype=torch.int64)
        for weight in (model.entry, model.exit, model.head,
                       *(weight for layer in model.weights for weight in layer.values())):
            key = weight.data_ptr()
            if key not in self.weights:
                trits = weight.view(weight.size(0), -1, 16)
                pos = ((trits == 1) * bits).sum(dim=-1)
                neg = ((trits == -1) * bits).sum(dim=-1)
                self.weights[key] = (pos | (neg << 16)).int().contiguous()

    def __call__(self, features, weights):
        x = features.to(torch.int16).contiguous()
        rows, columns = weights.shape
        y = torch.empty((1, rows), dtype=torch.float32)
        packed = self.weights[weights.data_ptr()]
        self.matvec(packed.data_ptr(), x.data_ptr(), y.data_ptr(), rows, columns, self.threads)
        return y


class CompiledCuda(torch.nn.Module):
    def __init__(self, cpu, dtype):
        super().__init__()
        self.dtype = dtype
        self.heads, self.head_dim = cpu.heads, cpu.head_dim
        self.scales = cpu.scales
        self.score_scale, self.bucket_scale = cpu.score_scale, cpu.bucket_scale
        self.embedding = cpu.embedding.cuda()
        self.encoding = cpu.encoding.cuda()
        self.positions = torch.arange(cpu.encoding.shape[0], device="cuda")
        self.entry = cpu.entry.to(device="cuda", dtype=dtype)
        self.exit = cpu.exit.to(device="cuda", dtype=dtype)
        self.head = cpu.head.to(device="cuda", dtype=dtype)
        self.weights = []
        layers = {}
        ffn = {}
        for weights in cpu.weights:
            key = weights["q"].data_ptr()
            if key not in layers:
                qkv = torch.cat([weights[k] for k in ("q", "k", "v")])
                ff_key = weights["ff_in"].data_ptr()
                if ff_key not in ffn:
                    ffn[ff_key] = tuple(weights[name].to(device="cuda", dtype=dtype)
                                        for name in ("ff_in", "ff_out"))
                layers[key] = (qkv.to(device="cuda", dtype=dtype),
                               weights["o"].to(device="cuda", dtype=dtype), *ffn[ff_key])
            self.weights.append(layers[key])
        self.register_buffer("keys", torch.zeros_like(cpu.keys, device="cuda"))
        self.register_buffer("values", torch.zeros_like(self.keys))

    def linear(self, x, weight):
        if self.dtype == torch.float32:
            return torch.mm(x, weight.T)
        return torch.mm(x.to(self.dtype), weight.T, out_dtype=torch.float32)

    def forward(self, token, pos):
        x = self.embedding.index_select(0, token)
        x = clamp8((self.linear(8 * x, self.entry) * self.scales["in"]).floor())
        x = x + self.encoding.index_select(0, pos)
        causal = self.positions <= pos
        for index, (qkv, o, ff_in, ff_out) in enumerate(self.weights):
            q, k, v = self.linear(x, qkv).chunk(3, dim=-1)
            q, k, v = (clamp8((part * self.scales[name]).floor()).view(self.heads, 1, self.head_dim)
                       for part, name in zip((q, k, v), ("q", "k", "v")))
            keys, values = self.keys[index], self.values[index]
            keys.index_copy_(1, pos, k)
            values.index_copy_(1, pos, v)
            scores = ((q * keys).sum(dim=-1) * self.score_scale).floor()
            peak = scores.masked_fill(~causal, -float("inf")).amax(dim=-1, keepdim=True)
            bucket = ((peak - scores) * self.bucket_scale).floor().clamp(0, 8)
            exp = torch.where(causal, 128 >> bucket.int(), 0)
            numerator = (exp.unsqueeze(-1) * values).sum(dim=1).int()
            context = torch.div(numerator, exp.sum(dim=-1, keepdim=True).int(),
                                rounding_mode="floor").float().reshape(1, -1)
            mixed = clamp8(x + clamp8((self.linear(context, o) * self.scales["o"]).floor()))
            hidden = (self.linear(mixed, ff_in) * self.scales["ff_in"]).floor().clamp(0, 127)
            x = clamp8(mixed + clamp8((self.linear(hidden, ff_out) * self.scales["ff_out"]).floor()))
        x = clamp8((self.linear(x, self.exit) * self.scales["out"]).floor())
        logits = (self.linear(x, self.head) * self.scales["head"]).floor()
        return logits, logits.argmax(dim=-1)


def replay(step, reset, tasks, repeats, cuda):
    samples = []
    for repeat in range(repeats + 1):
        for prefix, tokens, positions, reference, logits in tasks:
            reset()
            if cuda:
                torch.cuda.synchronize()
            for index, position in enumerate(positions):
                source = tokens[index] if index < prefix else greedy
                start = perf_counter_ns()
                output, greedy = step(source, position)
                if cuda:
                    torch.cuda.synchronize()
                elapsed = perf_counter_ns() - start
                if repeat == 0:
                    if greedy.item() != reference[index] or not torch.equal(output[0].cpu(), logits[index]):
                        raise RuntimeError(f"Parity failed at position {index + 1}: "
                                           f"greedy {greedy.item()}, expected {reference[index]}")
                else:
                    samples.append(elapsed)
    return {"mean_us": mean(samples) / 1000, "median_us": median(samples) / 1000,
            "tokens_per_second": 1e9 / mean(samples), "samples": len(samples),
            "verified_tokens": sum(len(task[1]) for task in tasks),
            "verified_logits": sum(task[-1].numel() for task in tasks)}


def task_tensors(golden, device):
    tasks = []
    for task in (*golden["tasks"], golden["stress"]):
        frames = task["frames"]
        tokens = torch.tensor([[f["token"]] for f in frames], device=device)
        positions = torch.arange(len(frames), device=device).view(-1, 1)
        tasks.append((task["prompt_length"], list(tokens.unbind()), list(positions.unbind()),
                      [f["next_token"] for f in frames], torch.tensor([f["logits"] for f in frames])))
    if [len(task[1]) for task in tasks] != [96, 96]:
        raise ValueError("Expected the two 96-token KV260 replay sequences")
    return tasks


def write_report(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    rows = ["| Backend | CPU intra-op or kernel threads | Mean (µs/token) | Median (µs/token) | Tokens/s | Exact tokens/logits |",
            "|---|---:|---:|---:|---:|---:|"]
    for run in result["runs"]:
        rows.append(f"| {run['backend']} | {run['threads']} | {run['mean_us']:,.2f} | "
                    f"{run['median_us']:,.2f} | {run['tokens_per_second']:,.0f} | "
                    f"{run['verified_tokens']:,} / {run['verified_logits']:,} |")
    body = ["# shared_5m software baselines", "",
            f"{result['cpu']} · {result['gpu']} · PyTorch {result['torch']} · batch 1 · {result['repeats']} timed replays.",
            f"Host platform `{result['platform']}`. OpenMP wait policy `{result['omp_wait_policy']}`.",
            "", *rows, "",
            "Every row replays the frozen two 96-token sequences used for KV260 parity. Prompt positions use the "
            "fixture input; continuation positions feed back the backend's own greedy token. Tokenization, model "
            "loading, compilation, and a complete parity warm-up are outside timing. Greedy selection is timed. "
            "CUDA rows use a resident KV cache, mask unused context positions, and synchronize after each token. "
            "FP16 uses half-precision projection inputs with FP32 dot-product outputs and FP32 attention arithmetic. "
            "The AVX2 rows replace PyTorch linear layers with a 2-bit packed ternary GEMV called from the eager "
            "forward. PyTorch attention runs on one CPU thread for every AVX2 row."]
    if result["failures"]:
        body += ["", "### Unmeasured configurations", "", *[f"- {f}" for f in result["failures"]]]
    path.with_suffix(".md").write_text("\n".join(body) + "\n", encoding="utf-8")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--device", choices=("all", "cpu", "cuda"), default="all")
    parser.add_argument("--native-library", type=Path)
    parser.add_argument("--output", type=Path, default=REPORT)
    parser.add_argument("--cpu-label", default=platform.processor() or platform.machine())
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    torch.set_num_interop_threads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    weights, trajectory = (FIXTURE / name for name in ("weights.json", "trajectory.json.gz"))
    metadata, golden = read_json(weights), read_json(trajectory)
    model = CachedTransformer(metadata)
    result = {"cpu": args.cpu_label, "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "CUDA unavailable",
              "torch": torch.__version__, "cuda": torch.version.cuda, "batch": 1, "repeats": args.repeats,
              "platform": platform.platform(), "omp_wait_policy": os.environ.get("OMP_WAIT_POLICY", "default"),
              "weights_sha256": sha256(weights.read_bytes()).hexdigest(),
              "trajectory_sha256": sha256(trajectory.read_bytes()).hexdigest(),
              "external_runners": [p for p in ("bitnet", "llama-bench", "llama-cli") if which(p)],
              "runs": [], "failures": []}

    def record(label, threads, step, reset, tasks, cuda=False):
        print(f"Running {label} ({threads} thread setting)", flush=True)
        stats = replay(step, reset, tasks, args.repeats, cuda)
        result["runs"].append({"backend": label, "threads": threads, **stats})
        print(f"{stats['tokens_per_second']:,.1f} tokens/s, {stats['verified_tokens']} matching tokens", flush=True)
        write_report(args.output, result)

    if args.device in ("all", "cpu"):
        tasks = task_tensors(golden, "cpu")

        def step(token, _):
            logits = model.step(token)
            return logits, logits.argmax(dim=-1)

        for threads in THREADS:
            torch.set_num_threads(threads)
            record("PyTorch eager FP32 CPU", threads, step, model.reset, tasks)
        if args.native_library:
            torch.set_num_threads(1)
            packed = PackedLinear(args.native_library.resolve(), 1, model)
            model.linear = packed
            for threads in THREADS:
                packed.threads = threads
                record("AVX2 packed ternary CPU", threads, step, model.reset, tasks)
        else:
            result["failures"].append("AVX2 requires the compiled library supplied via `--native-library`.")

    if args.device in ("all", "cuda"):
        if not torch.cuda.is_available():
            result["failures"].append("CUDA is unavailable in this PyTorch environment.")
        else:
            torch.set_num_threads(1)
            tasks = task_tensors(golden, "cuda")
            for dtype in (torch.float32, torch.float16):
                label = f"PyTorch compile {'FP32' if dtype == torch.float32 else 'FP16'} CUDA"
                try:
                    gpu = CompiledCuda(model, dtype).eval()
                    compiled = torch.compile(gpu, fullgraph=True, dynamic=False)

                    def reset():
                        gpu.keys.zero_()
                        gpu.values.zero_()

                    record(label, 1, compiled, reset, tasks, cuda=True)
                except Exception as error:
                    reason = " ".join(str(error).split())[:400]
                    detail = f"{label} · {type(error).__name__}: {reason}"
                    result["failures"].append(detail)
                    traceback.print_exc()
    write_report(args.output, result)
    return bool(result["failures"])


if __name__ == "__main__":
    raise SystemExit(main())
