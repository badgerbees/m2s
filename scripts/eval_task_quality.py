# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Measure TinyStories likelihood and lexical diversity on captured RTL replies."""

import argparse
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
import re
from shutil import copyfile

from m2s.codegen_kv260 import compile_kv260_5m, shared_5m_weight_hashes
from sim.kv260 import fingerprint, verify_kv260


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT/"examples/kv260_transformer/shared_5m"
OUT = ROOT/"build/kv260_transformer/shared_5m/task_quality"
CORPUS = ROOT/"build/kv260_bpe_corpus"
PROMPTS, PREFIX, GENERATED, CONTEXT, VALID_STORIES = 64, 16, 48, 96, 512
TARGET_PPL = 6.0


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, payload):
    path.write_text(json.dumps(payload,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")


def freeze(state, reference_checkpoint, out):
    import torch
    from examples.kv260_transformer import train_bpe as reference

    torch.set_num_threads(4)
    reference.configure_shared()
    snapshot = torch.load(state,map_location="cpu",weights_only=True)
    model = reference.Model(shared=True)
    model.load_state_dict(snapshot["model"])
    out.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode():
        write_json(out/"weights.json",reference.export_weights(model))
    copyfile(reference_checkpoint/"tokenizer.json",out/"tokenizer.json")
    write_json(out/"training.json",{"continuation_steps":snapshot["steps"],
        "monitor_perplexity":snapshot["monitor_perplexity"],"initial_weight_sha256":digest(reference_checkpoint/"weights.json"),
        "weight_sha256":digest(out/"weights.json")})


def diversity(completions):
    bigrams, n_bigram, n_fourgram, repeats = set(), 0, 0, 0
    for text in completions:
        words = re.findall(r"[^\W_]+(?:['’][^\W_]+)*",text.casefold())
        pairs = list(zip(words,words[1:]))
        fours = list(zip(words,words[1:],words[2:],words[3:]))
        bigrams.update(pairs)
        n_bigram += len(pairs)
        n_fourgram += len(fours)
        repeats += len(fours)-len(set(fours))
    return {
        "rep4":repeats/n_fourgram if n_fourgram else None,
        "distinct2":len(bigrams)/n_bigram if n_bigram else None,
        "bigram_count":n_bigram,"fourgram_count":n_fourgram,
    }


def prepare(checkpoint, out, cache, device):
    import torch
    from torch.nn import functional as F
    from tokenizers import Tokenizer
    from examples.kv260_transformer import train_bpe as reference

    torch.set_num_threads(6)
    torch.set_float32_matmul_precision("highest")
    weights = checkpoint/"weights.json"
    tokenizer_path = checkpoint/"tokenizer.json"
    model = reference.load_shared_export(weights,device).eval()
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    cache.mkdir(parents=True,exist_ok=True)
    valid, valid_hash = reference.get_split(cache,"valid")
    if valid_hash != read_json(PROFILE/"metrics.json")["corpus_sha256"]["valid"]:
        raise ValueError("Validation cache does not match the pinned TinyStories split")
    # Exclude the prefix used for selecting training checkpoints.
    pool = list(range(1536,len(valid)))
    selected = Random(21043).sample(pool,VALID_STORIES)
    encoded = tokenizer.encode_batch([valid[i] for i in selected],add_special_tokens=False)
    bos, eos = (tokenizer.token_to_id(token) for token in ("<s>","</s>"))
    stories = [[bos,*story.ids,eos] for story in encoded]
    eligible = [story for story in stories if len(story) > CONTEXT and
                "\ufffd" not in tokenizer.decode(story[:PREFIX])]
    if len(eligible) <= PROMPTS:
        raise ValueError("Need 64 eligible held-out stories and one independent cache-boundary story")
    prompts = [s[:PREFIX] for s in eligible[:PROMPTS]]
    stress = eligible[PROMPTS][:CONTEXT]
    windows = [s[i:i+CONTEXT+1] for s in stories for i in range(0,len(s)-1,CONTEXT)]
    targets = sum(len(w)-1 for w in windows)
    out.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode():
        losses = []
        for i in range(0,len(windows),16):
            group = windows[i:i+16]
            x = torch.tensor([w[:-1]+[eos]*(CONTEXT+1-len(w)) for w in group],device=device)
            y = torch.tensor([w[1:]+[-100]*(CONTEXT+1-len(w)) for w in group],device=device)
            logits = model(x)/reference.LOGIT_SCALE
            losses.append(F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction="sum").item())
        ppl = math.exp(math.fsum(losses)/targets)
        print(f"Validation PPL {ppl:.4f} on {targets:,} held-out BPE targets",flush=True)
        feeds, logits, tokens = reference.greedy(model,torch.tensor(prompts,device=device),GENERATED)
        if not all(torch.equal(model(chunk),expected) for chunk,expected in zip(feeds.split(8),logits.split(8))):
            raise ValueError("Batched and incremental PyTorch logits differ")
        stress_input = torch.tensor([stress],device=device)
        stress_logits = model(stress_input)[0]

    def frames(feed, scores, replies):
        return [{"token":token,"logits":row,"next_token":reply} for token,row,reply in zip(feed,scores,replies)]

    trajectory = out/"quality_trajectory.json.gz"
    with gzip.open(trajectory,"wt",encoding="utf-8",compresslevel=4) as stream:
        json.dump({"tasks":[{"prompt_length":PREFIX,"frames":frames(a,b,c)} for a,b,c in
                            zip(feeds.tolist(),logits.to(torch.int16).tolist(),tokens.tolist())],
                   "stress":{"prompt_length":CONTEXT,"frames":frames(
                       stress,stress_logits.to(torch.int16).tolist(),stress_logits.argmax(-1).tolist())}},
                  stream,separators=(",",":"))
    compile_kv260_5m(read_json(weights),out,"hybrid")
    metadata = {"weight_sha256":digest(weights),"tokenizer_sha256":digest(tokenizer_path),
                "trajectory_sha256":digest(trajectory),"validation_sha256":valid_hash,
                "validation_stories":VALID_STORIES,"validation_tokens":targets,"perplexity":ppl,
                "dataset_revision":reference.REVISION,"prompt_tokens":PREFIX,"decode_budget":GENERATED,
                "prompts":PROMPTS,"eos":eos,"rtl":fingerprint(out)}
    if (checkpoint/"training.json").is_file():
        training = read_json(checkpoint/"training.json")
        if training["weight_sha256"] != metadata["weight_sha256"]:
            raise ValueError("Training summary does not match the checkpoint")
        metadata["training"] = training
    write_json(out/"evaluation.json",metadata)


def record_quality(checkpoint, out):
    from tokenizers import Tokenizer

    prepared = read_json(out/"evaluation.json")
    replay = read_json(out/"verified.json")
    tokenizer_path = checkpoint/"tokenizer.json"
    if (prepared["weight_sha256"] not in shared_5m_weight_hashes((checkpoint/"weights.json").read_bytes()) or
            prepared["tokenizer_sha256"] != digest(tokenizer_path) or
            prepared["trajectory_sha256"] != digest(out/"quality_trajectory.json.gz") or
            prepared["trajectory_sha256"] != replay["trajectory_sha256"] or
            prepared["rtl"] != replay["rtl"] or replay["rtl"] != fingerprint(out)):
        raise ValueError("Model, tokenizer, trajectory and Verilator result must match")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    with gzip.open(out/"quality_trajectory.json.gz","rt",encoding="utf-8") as stream:
        tasks = json.load(stream)["tasks"]
    replies = replay["reply_token_ids"]
    if len(tasks) != len(replies) or len(tasks) != prepared["prompts"]:
        raise ValueError("Missing captured prompts or RTL outputs")
    samples = []
    for task,reply in zip(tasks,replies):
        prefix = task["prompt_length"]
        prompt = tokenizer.decode([f["token"] for f in task["frames"][:prefix]])
        trimmed = reply[:reply.index(prepared["eos"])] if prepared["eos"] in reply else reply
        samples.append({"prompt":prompt,"hardware_output":tokenizer.decode(trimmed)})
    quality = {**prepared,**diversity(s["hardware_output"] for s in samples),
               "target_perplexity":TARGET_PPL,"meets_perplexity_target":prepared["perplexity"] < TARGET_PPL,
               "frames":replay["frames"],"logits":replay["logits"],"completion_tokens":replay["completion_tokens"],
               "completion_cycles":replay["completion_cycles"],
               "samples":[samples[i*(len(samples)-1)//4] for i in range(5)]}
    if (out/"resources.json").is_file():
        resources = read_json(out/"resources.json")
        if resources["rtl"] != replay["rtl"]:
            raise ValueError("Synthesis report does not match the evaluated checkpoint")
        quality["resources"] = {"lut6":resources["cells"]["LUT6"],"all_luts":resources["lut_cells"],
                               "uram288":resources["cells"]["URAM288"],"bram36":resources["bram36_equivalent"]}
    write_json(out/"quality.json",quality)
    (out/"task_quality.md").write_text(render_quality(quality)+"\n",encoding="utf-8")
    print(render_quality(quality))
    return quality


def render_quality(quality, title="TinyStories task quality", *, include_samples=True):
    def percent(value):
        return "Undefined" if value is None else f"{value:.2%}"

    throughput = quality["completion_tokens"]/quality["completion_cycles"]
    lines = [f"## {title}",""]
    if quality.get("training"):
        training = quality["training"]
        lines.extend([f"This checkpoint used {training['continuation_steps']:,} additional QAT steps after the "
                      f"frozen baseline. Its checkpoint-selection PPL was {training['monitor_perplexity']:.2f}.",""])
    lines.extend([
             f"Held-out validation PPL is **{quality['perplexity']:.2f}** over "
             f"{quality['validation_tokens']:,} BPE targets from {quality['validation_stories']} stories. "
             f"The validation target is below {TARGET_PPL:.1f}. "
             "Likelihood uses exact PyTorch logits with the checkpoint’s training temperature. "
             "Story windows score each next-token target once with up to 96 input tokens. "
             "The split excludes the validation prefix used during checkpoint selection.","",
             f"Across {quality['prompts']} held-out prompts, **Rep-4 is {percent(quality['rep4'])}** and "
             f"**Distinct-2 is {percent(quality['distinct2'])}**. Rep-4 counts duplicate four-gram "
             "occurrences within a completion. Distinct-2 divides unique bigrams by all bigrams across completions. "
             "Both use case-folded words and stop the generated text at the first end-of-story token.","",
             f"Verilator matched **100%** of {quality['frames']:,} PyTorch token replies and "
             f"{quality['logits']:,} logits, including the independent cache-boundary replay. "
             f"The prompt suite decoded {quality['completion_tokens']:,} tokens at "
             f"{throughput*200e6:,.0f} / {throughput*250e6:,.0f} tokens/s at assumed 200 / 250 MHz clocks. "
             f"Each prompt uses {quality['prompt_tokens']} BPE tokens and a {quality['decode_budget']}-token greedy budget.",""])
    if resources := quality.get("resources"):
        lines.extend([f"Yosys mapped {resources['lut6']:,} native LUT6 cells, {resources['all_luts']:,} total LUT cells, "
                      f"{resources['uram288']} URAM288s and {resources['bram36']:g} BRAM36 equivalents.",""])
    if include_samples:
        lines.extend(["The hardware text comes from captured RTL replies at five evenly spaced prompt indices.",""])
    for i,sample in enumerate(quality["samples"] if include_samples else (),1):
        lines.extend((f"**Prompt {i}**", "", "> "+sample["prompt"].strip().replace("\n","\n> "),"",
                      "**Hardware output**", "", "> "+(sample["hardware_output"].strip() or "[End of story]")
                      .replace("\n","\n> "),""))
    return "\n".join(lines).rstrip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","prepare","replay","report","all"),nargs="?",default="all")
    parser.add_argument("--checkpoint",type=Path,default=PROFILE)
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--cache",type=Path,default=CORPUS)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--workers",type=int,default=4,help="Independent Verilator replay processes")
    parser.add_argument("--state",type=Path,help="QAT state to freeze from a training checkpoint")
    args = parser.parse_args()
    out = args.output.resolve()
    if args.phase == "freeze":
        if args.state is None or out == OUT:
            parser.error("freeze requires --state and a separate --output directory")
        freeze(args.state,args.checkpoint,out)
    if args.phase in ("prepare","all"):
        prepare(args.checkpoint,out,args.cache,args.device)
    if args.phase in ("replay","all"):
        verify_kv260(out,out/"quality_trajectory.json.gz",capture_tokens=True,workers=args.workers)
    if args.phase in ("report","all"):
        record_quality(args.checkpoint,out)


if __name__ == "__main__":
    main()
