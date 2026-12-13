# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Replay frozen FPGA benchmark models with batch-one PyTorch on the host CPU."""

import argparse
from dataclasses import dataclass
import gzip
import json
import os
from pathlib import Path
import platform
from statistics import fmean, median
from time import perf_counter_ns

import torch
from torch.nn import functional as F

from m2s.codegen_kv260 import PROJECTIONS, bpe_matrix, shared_5m_weights, LEGACY_SHARED_5M, SHARED_5M


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT/"examples"


def read_json(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path,"rt",encoding="utf-8") as stream:
        return json.load(stream)


def tensor(rows):
    return torch.tensor(rows,dtype=torch.float32,device="cpu")


def clamp8(value):
    return value.clamp(-128,127)


@dataclass
class Sequence:
    inputs: tuple
    expected: torch.Tensor
    prompt: int = 0
    greedy: bool = False
    timed: bool = True
    timed_start: int = 0


class MLP:
    def __init__(self, weights, deadband=0):
        self.weights = [tensor(layer) for layer in weights["layers"]]
        self.scales = [1/(1<<shift) for shift in weights["right_shifts"]]
        self.normalize = weights.get("rms_norm",False)
        self.deadband = deadband
        self.held = torch.zeros(1,self.weights[0].size(1))
        self.thresholds = tensor([2,8,32,128])*self.weights[0].size(0)

    def reset(self):
        self.held.zero_()

    def step(self, inputs):
        if self.deadband:
            self.held = torch.where((inputs-self.held).abs()>self.deadband,inputs,self.held)
            inputs = self.held
        h = (F.linear(inputs,self.weights[0])*self.scales[0]).floor_().clamp_(0,15)
        if self.normalize:
            exponent = 2-(h.square().sum(dim=-1,keepdim=True)>=self.thresholds).sum()
            h = torch.ldexp(h,exponent).floor_().clamp_(0,15)
        y = (F.linear(h,self.weights[1])*self.scales[1]).floor_()
        return clamp8(y) if self.normalize else y.clamp_(-8,7)


class CachedTransformer:
    def __init__(self, model, *, linear=F.linear):
        self.linear = linear
        width, context = model["width"], model["max_seq"]
        self.heads = model.get("heads",1)
        self.head_dim = width//self.heads
        self.entry = self.exit = None
        if model["model_type"] == "tiny_transformer":
            block = model["projections"]
            layers = [block]
            self.embedding = tensor(model["embedding"])
            self.head = tensor(block["head"])
            shifts = dict.fromkeys((*PROJECTIONS,"head"),1)
            period, score_shift, bucket_shift = 7,2,5
        else:
            rank, vocab, ff_width = (model[k] for k in ("rank","vocabulary_size","ff_width"))
            if model["model_type"] in (SHARED_5M, LEGACY_SHARED_5M):
                entry,groups,ff,exit_weights,embedding = shared_5m_weights(model)
                shared_ff = {k:tensor(w) for k,w in ff.items()}
                unique = [{**{k:tensor(w) for k,w in group.items()},**shared_ff} for group in groups]
                layers = [unique[i//2] for i in range(model["layers"])]
            else:
                entry = bpe_matrix(model["entry"],width,rank)
                exit_weights = bpe_matrix(model["exit"],rank,width)
                embedding = bpe_matrix(model["embedding"],vocab,rank)
                layers = [{name:bpe_matrix(block[name],ff_width if name=="ff_in" else width,
                                          ff_width if name=="ff_out" else width)
                           for name in PROJECTIONS} for block in model["layers"]]
            self.entry, self.exit = tensor(entry), tensor(exit_weights)
            self.head = self.embedding = tensor(embedding)
            shifts = model["shifts"]
            period, score_shift, bucket_shift = 9,3,model["bucket_shift"]
        self.weights = [{name:torch.as_tensor(w,dtype=torch.float32,device="cpu")
                         for name,w in layer.items()} for layer in layers]
        self.scales = {k:1/(1<<v) for k,v in shifts.items()}
        self.score_scale, self.bucket_scale = 1/(1<<score_shift),1/(1<<bucket_shift)
        positions = torch.arange(context)[:,None] >> (torch.arange(width) % period)
        self.encoding = (2*(positions&1)-1).float()
        self.keys = torch.empty(len(layers),self.heads,context,self.head_dim)
        self.values = torch.empty_like(self.keys)
        self.position = 0

    def reset(self):
        self.position = 0

    def step(self, token):
        pos = self.position
        self.position += 1
        x = self.embedding[token]
        if self.entry is not None:
            x = clamp8((self.linear(8*x,self.entry)*self.scales["in"]).floor_())
        x = x+self.encoding[pos]
        for layer,weights in enumerate(self.weights):
            def project(name,features):
                return clamp8((self.linear(features,weights[name])*self.scales[name]).floor_())
            q,k,v = (project(name,x).view(self.heads,1,self.head_dim) for name in ("q","k","v"))
            self.keys[layer,:,pos:pos+1] = k
            self.values[layer,:,pos:pos+1] = v
            keys,values = self.keys[layer,:,:pos+1],self.values[layer,:,:pos+1]
            scores = ((q @ keys.transpose(1,2))*self.score_scale).floor_()
            bucket = ((scores.amax(dim=-1,keepdim=True)-scores)*self.bucket_scale).floor_().clamp_(0,8)
            exp = (128 >> bucket.to(torch.int32)).float()
            context = ((exp @ values)/exp.sum(dim=-1,keepdim=True)).floor_().reshape(1,-1)
            mixed = clamp8(x+project("o",context))
            x = clamp8(mixed+project("ff_out",project("ff_in",mixed).clamp_min_(0)))
        if self.exit is not None:
            x = clamp8((self.linear(x,self.exit)*self.scales["out"]).floor_())
        logits = (self.linear(x,self.head)*self.scales["head"]).floor_()
        return logits if self.exit is not None else clamp8(logits)


def transformer_sequences(path):
    golden = read_json(path)
    tasks = golden.get("tasks",[golden])
    decode_only = path.parent.name == "bpe"
    sequences = [
        Sequence(tuple(torch.tensor([f["token"]]) for f in task["frames"]),
                 tensor([f["logits"] for f in task["frames"]]),task["prompt_length"],greedy=True,
                 timed_start=task["prompt_length"]-1 if decode_only else 0)
        for task in tasks
    ]
    if "stress" in golden:
        stress = golden["stress"]
        sequences.append(Sequence(tuple(torch.tensor([f["token"]]) for f in stress["frames"]),
                                  tensor([f["logits"] for f in stress["frames"]]),
                                  stress["prompt_length"],greedy=True,timed=not decode_only))
    return sequences


def replay(model, sequences, *, check=False, measure=False, token_output=False):
    samples = []
    for sequence in sequences:
        if measure and not sequence.timed:
            continue
        model.reset()
        for index,inputs in enumerate(sequence.inputs):
            if sequence.greedy and index>=sequence.prompt:
                inputs = token
            start = perf_counter_ns() if measure else 0
            output = model.step(inputs)
            if token_output:
                token = output.argmax(dim=-1)
            if measure and index>=sequence.timed_start:
                samples.append(perf_counter_ns()-start)
            if check and not torch.equal(output[0],sequence.expected[index]):
                raise RuntimeError(f"CPU logits disagree with the frozen replay at position {index+1}")
    return samples


def benchmark(model,sequences,repeats,unit):
    token_output = unit == "tokens/s"
    replay(model,sequences,check=True,token_output=token_output)
    samples = [t for _ in range(repeats)
               for t in replay(model,sequences,measure=True,token_output=token_output)]
    elapsed = fmean(samples)
    return {"mean_us":elapsed/1000,"median_us":median(samples)/1000,"rate":1e9/elapsed,
            "unit":unit,"samples":len(samples),
            "verified_logits":sum(s.expected.numel() for s in sequences)}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads",type=int,default=1)
    parser.add_argument("--repeats",type=int,default=5)
    args = parser.parse_args()
    if min(args.threads,args.repeats)<1:
        parser.error("threads and repeats must be positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    cartpole = ROOT/"model"/"robotics"
    nano_lm = MODELS/"tiny_lm"
    original = read_json(cartpole/"golden_trajectory.json")
    tau1 = read_json(cartpole/"golden_trajectory_tau1.json")
    tiny_lm = read_json(nano_lm/"trajectory.json")
    nets = [
        ("CartPole τ=1",MLP(read_json(cartpole/"weights.json"),deadband=1),
         [Sequence(tuple(tensor([f["input"]]) for f in original),tensor([f["output"] for f in tau1]))],"inf/s"),
        ("Tiny LM",MLP(read_json(nano_lm/"weights.json")),
         [Sequence(tuple(tensor([f["input"]]) for f in tiny_lm),tensor([f["output"] for f in tiny_lm]))],"tokens/s"),
    ]
    for label,directory in (
        ("Tiny Transformer",MODELS/"tiny_transformer"),
        ("KV260 Compact BPE",MODELS/"kv260_transformer"/"bpe"),
        ("KV260 shared 5M",MODELS/"kv260_transformer"/"shared_5m"),
    ):
        path = directory/"trajectory.json"
        if not path.exists():
            path = directory/"trajectory.json.gz"
        nets.append((label,CachedTransformer(read_json(directory/"weights.json")),transformer_sequences(path),"tokens/s"))
    results = {}
    for name,model,sequences,unit in nets:
        results[name] = benchmark(model,sequences,args.repeats,unit)
        stats = results[name]
        print(f"{name.replace('τ','tau')}  {stats['mean_us']:.2f} us  {stats['rate']:,.0f} {unit}",flush=True)
    cpu = os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        cpu = next((line.split(":",1)[1].strip() for line in cpuinfo.read_text().splitlines()
                    if line.startswith("model name")),cpu)
    summary = {"cpu":cpu,"platform":platform.platform(),"torch":torch.__version__,
               "threads":args.threads,"batch":1,"repeats":args.repeats,"models":results}
    dest = ROOT/"build"/"cpu_baseline"
    dest.mkdir(parents=True,exist_ok=True)
    (dest/"benchmark.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    rows = ["| Model | Mean latency (µs) | Median latency (µs) | Throughput | Verified logits |",
            "|---|---:|---:|---:|---:|"]
    for name,m in results.items():
        rows.append(f"| {name} | {m['mean_us']:.2f} | {m['median_us']:.2f} | "
                    f"{m['rate']:,.0f} {m['unit']} | {m['verified_logits']:,} |")
    note = ("Batch 1 with warm weights, eager PyTorch FP32 kernels implementing the exact quantized forward, "
            "and greedy selection for language models. Compact BPE times held-out generation after prefill. "
            "Tiny Transformer and the shared 5M model time all context positions. "
            "Tokenization, model loading and host transport are outside timing.")
    (dest/"benchmark.md").write_text("# PyTorch CPU baseline\n\n"+
        f"{cpu}, PyTorch {torch.__version__}, {args.threads} CPU intra-op thread(s), {args.repeats} repeats.\n\n"+
        "\n".join(rows)+f"\n\n{note}\n",encoding="utf-8")


if __name__ == "__main__":
    main()
