# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Fit a ternary command parser on a bounded slice of CLINC150."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
from urllib.request import urlopen

from rtl_gen.gen_baseline import emit_model, write_model
from sim.run import verify
from synth.run import build_target
from .eval_task_quality import ROOT, digest, read_json, write_json


OUT = ROOT/"build/edge_commands"
REVISION = "828f8093932c8fe6ca7936c3d2e52903b1c523de"
DATA_SHA = "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0"
INTENTS = ("alarm","change_volume","find_phone","make_call","next_song","play_music",
           "reset_settings","smart_home","sync_device","timer","weather","what_song")
SHIFTS = (2,2)


def words(text):
    return tuple(re.findall(r"[^\W_]+",text.casefold()))


def features(text):
    tokens = words(text)
    terms = {re.sub(r"(?<=\w{4})s$","",word) for word in tokens}
    return terms | {" ".join(pair) for pair in zip(tokens,tokens[1:])}


def dataset(out):
    file = out/"clinc150.json"
    if not file.is_file():
        url = f"https://raw.githubusercontent.com/clinc/oos-eval/{REVISION}/data/data_full.json"
        with urlopen(url,timeout=60) as stream:
            payload = stream.read()
        if sha256(payload).hexdigest() != DATA_SHA:
            raise ValueError("Unexpected contents in the pinned CLINC150 file")
        file.write_bytes(payload)
    if digest(file) != DATA_SHA:
        raise ValueError("Cached CLINC150 file does not match the pinned revision")
    source = read_json(file)
    groups, seen = {}, set()
    for split in ("train","val","test"):
        records = []
        for text,label in source[split]:
            normalized = words(text)
            if label in INTENTS and normalized not in seen:
                records.append((text,INTENTS.index(label)))
                seen.add(normalized)
        if set(label for _,label in records) != set(range(len(INTENTS))):
            raise ValueError(f"Missing class coverage in the CLINC150 {split} split")
        groups[split] = records
    return groups


def select_features(records, count):
    by_class = [Counter() for _ in INTENTS]
    counts = Counter(label for _,label in records)
    for text,label in records:
        by_class[label].update(features(text))
    all_counts = sum(by_class,Counter())
    rankings = [iter(sorted(freq,key=lambda term:(
        -(freq[term]/counts[i]-(all_counts[term]-freq[term])/(len(records)-counts[i])),term)))
        for i,freq in enumerate(by_class)]
    chosen = {}
    while len(chosen) < count:
        before = len(chosen)
        for ranking in rankings:
            term = next((term for term in ranking if term not in chosen and all_counts[term]>=3),None)
            if term:
                chosen[term] = None
            if len(chosen) == count:
                return list(chosen)
        if len(chosen) == before:
            raise ValueError("Training corpus cannot fill the fixed-width encoder")


def encode(text, vocabulary):
    terms = features(text)
    return [7 if term in terms else 0 for term in vocabulary]+[7]


def prepare(out):
    import torch
    from torch.nn import functional as F

    torch.set_num_threads(2)
    out.mkdir(parents=True,exist_ok=True)
    data = dataset(out)
    def arrays(split, vocabulary):
        return (torch.tensor([encode(text,vocabulary) for text,_ in data[split]],dtype=torch.float32),
                torch.tensor([label for _,label in data[split]]))

    def forward(x,layers,shifts):
        for i,(weight,shift) in enumerate(zip(layers,shifts)):
            ternary = (weight>=0.3).to(x.dtype)-(weight<=-0.3).to(x.dtype)
            raw = F.linear(x,ternary+(weight-weight.detach()))/(1<<shift)
            low,high = (0,15) if i==0 else (-8,7)
            smooth = raw.clamp(low,high)
            x = smooth+(raw.floor().clamp(low,high)-smooth).detach()
        return x

    best, selected = (-1,float("-inf")), None
    for width,shifts in ((64,SHIFTS),(128,(3,2)),(192,(3,2))):
        vocabulary = select_features(data["train"],width-1)
        train_x,train_y = arrays("train",vocabulary)
        val_x,val_y = arrays("val",vocabulary)
        for seed in (158,159,160,161):
            torch.manual_seed(seed)
            weights = [torch.nn.Parameter(torch.randn(64,width)*0.21),
                       torch.nn.Parameter(torch.randn(len(INTENTS),64)*0.21)]
            optimizer = torch.optim.AdamW(weights,lr=0.004)
            for _ in range(140):
                for batch in torch.randperm(len(train_x)).split(128):
                    optimizer.zero_grad()
                    F.cross_entropy(forward(train_x[batch],weights,shifts)/2,train_y[batch]).backward()
                    optimizer.step()
                with torch.no_grad():
                    logits = forward(val_x,weights,shifts)
                    score = (int((logits.argmax(1)==val_y).sum()),-F.cross_entropy(logits/2,val_y).item())
                    if score > best:
                        best = score
                        layers = [((w>=0.3).int()-(w<=-0.3).int()).tolist() for w in weights]
                        selected = vocabulary,shifts,layers
        print(f"Validation selection through {width} channels: {best[0]}/{len(val_y)}",flush=True)

    vocabulary,shifts,layers = selected
    test_x,test_y = arrays("test",vocabulary)
    # The exported integer graph is the source of every expected RTL logit.
    x = test_x.int()
    for i,(layer,shift) in enumerate(zip(layers,shifts)):
        bounds = (0,15) if i==0 else (-8,7)
        x = ((x @ torch.tensor(layer,dtype=torch.int32).T) >> shift).clamp(*bounds)
    output = x.argmax(1)
    write_json(out/"weights.json",{"layers":layers,"right_shifts":shifts})
    write_json(out/"golden.json",[{"input":a,"output":b} for a,b in zip(test_x.int().tolist(),x.tolist())])
    write_model(out,*emit_model(layers,shifts,action_head=True,binary_seven=True))
    write_json(out/"evaluation.json",{"validation_correct":best[0],"validation_count":len(val_y),
        "test_correct":int((output==test_y).sum()),"test_count":len(test_y),"train_count":len(train_y),
        "labels":INTENTS,"features":vocabulary,"data_sha256":DATA_SHA,
        "artifact_sha256":{name:digest(out/name) for name in ("weights.json","golden.json","m2s_core.sv","rtl.json")}})
    print(f"CLINC150 held-out exact match {int((output==test_y).sum())}/{len(test_y)}",flush=True)


def benchmark(out):
    evidence = read_json(out/"evaluation.json")
    if any(digest(out/name)!=expected for name,expected in evidence["artifact_sha256"].items()):
        raise ValueError("Edge command evaluation and RTL artifacts do not match")
    verify(out,out/"golden.json")
    build_target("ecp5","baseline",out,seed=1,results=out,frequency=100)
    metrics = read_json(out/"summary.json")
    accuracy = evidence["test_correct"]/evidence["test_count"]
    peak = metrics["peak_inferences_per_sec"]
    latency = read_json(out/"rtl.json")["action_latency_cycles"]
    quality = {**evidence,"exact_match":accuracy,"rtl_verified":True,"fmax_mhz":metrics["fmax_mhz"],
               "peak_action_tokens_per_sec":peak,"latency_cycles":latency}
    write_json(out/"quality.json",quality)
    report = f"""# Edge Command / QA Parsing

The closed-set task maps English requests to one canonical intent string. The set contains {len(INTENTS)} device command and question classes. The encoder uses training-selected word and bigram features. Normalized duplicates are removed within and across the published train, validation and test splits. [CLINC150 dataset](https://github.com/clinc/oos-eval/tree/{REVISION})

| Measure | Result |
|---|---:|
| Train / validation / held-out requests | {evidence['train_count']:,} / {evidence['validation_count']:,} / {evidence['test_count']:,} |
| Held-out exact-match accuracy | **{accuracy:.2%}** ({evidence['test_correct']}/{evidence['test_count']}) |
| Verilator parity | 100% across {evidence['test_count']*len(INTENTS):,} logits and {evidence['test_count']:,} action IDs |
| ECP5-85F out-of-context Fmax | {metrics['fmax_mhz']:.2f} MHz |
| Action latency | {latency} cycles |
| Peak core throughput | {peak:,} action tokens/s |

Each inference yields one RTL argmax action ID, counted as one task token. The host encodes text and maps the ID to its canonical string. Throughput is the post-route core rate and excludes those host steps and transport.
"""
    (out/"benchmark.md").write_text(report,encoding="utf-8")
    print(report,end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","benchmark","all"),nargs="?",default="all")
    parser.add_argument("--output",type=Path,default=OUT)
    args = parser.parse_args()
    out = args.output.resolve()
    if args.phase in ("prepare","all"):
        prepare(out)
    if args.phase in ("benchmark","all"):
        benchmark(out)


if __name__ == "__main__":
    main()
