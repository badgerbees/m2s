# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Train and export the fixed KV260 BPE TinyStories model."""

import argparse
from array import array
from hashlib import sha256
import gzip
import json
import math
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .train_export import quantize, ste
else:
    from train_export import quantize, ste


REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
WIDTH, HEADS, FF, LAYERS, CONTEXT, VOCAB, RANK = 384, 6, 96, 4, 512, 2048, 64
SHIFTS = {"in":2, "q":4, "k":4, "v":4, "o":4, "ff_in":4, "ff_out":3, "out":4, "head":0}
PROJECTIONS = ("q", "k", "v", "o", "ff_in", "ff_out")
LOGIT_SCALE = 12
BUCKET_SHIFT = 6
SPECIALS = ["<unk>", "<s>", "</s>"]


def configure_shared():
    global WIDTH, HEADS, FF, LAYERS, CONTEXT
    WIDTH, HEADS, FF, LAYERS, CONTEXT = 512,8,1536,6,96
    SHIFTS.update(q=5,k=5,v=5,o=5,ff_in=5,ff_out=6,out=5)


def get_split(cache, split):
    path = cache / f"{split}.txt"
    if not path.is_file():
        url = f"https://huggingface.co/datasets/roneneldan/TinyStories/resolve/{REVISION}/TinyStoriesV2-GPT4-{split}.txt?download=true"
        headers = {"Range":"bytes=0-116391935"} if split == "train" else {}
        with urlopen(Request(url,headers=headers),timeout=90) as response:
            payload = response.read(116391936 if split == "train" else -1)
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(payload)
        temporary.replace(path)
    raw = path.read_bytes()
    stories = raw.decode("utf-8",errors="replace").split("<|endoftext|>")
    if split == "train":
        stories.pop()
    return [story.strip() for story in stories if story.strip()],sha256(raw).hexdigest()


def tokenize(cache, train, valid, tokenizer=None):
    if tokenizer is None:
        tokenizer = Tokenizer(models.BPE(unk_token=SPECIALS[0]))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        tokenizer.train_from_iterator(train[:24000],trainers.BpeTrainer(
            vocab_size=VOCAB,special_tokens=SPECIALS,initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False))
    if tokenizer.get_vocab_size() != VOCAB:
        raise ValueError("TinyStories sample did not fill the 2,048-token vocabulary")

    def encode(stories):
        return [[1,*tokens.ids,2] for tokens in tokenizer.encode_batch(stories,add_special_tokens=False)]

    packed = array("h")
    for offset in range(0,len(train),2048):
        for story in encode(train[offset:offset+2048]):
            packed.extend(story)
    tokenizer.save(str(cache/"tokenizer.json"))
    return tokenizer,torch.frombuffer(packed,dtype=torch.int16),encode(valid[:1536])


def ternary(weights):
    return (weights >= 0.18).to(weights.dtype) - (weights <= -0.18).to(weights.dtype)


def project(name,x,w):
    raw = F.linear(x,w)/(1 << SHIFTS[name])
    return raw if name == "head" else quantize(raw)


def position_encoding(positions,device):
    return (2*((positions[...,None] >> (torch.arange(WIDTH,device=device) % 9)) & 1)-1).float()


def attention(q,k,v,causal=None):
    scores = (q @ k.transpose(-1,-2))/8
    scores = ste(scores,scores.floor())
    if causal is not None:
        scores = scores.masked_fill(~causal,-1e8)
    detached = scores.detach()
    bucket = ((detached.amax(dim=-1,keepdim=True)-detached)/64).floor().clamp(0,8).to(torch.int32)
    numerator = (128 >> bucket).float()
    exact = ((numerator @ v)/numerator.sum(dim=-1,keepdim=True)).floor()
    if not torch.is_grad_enabled():
        return exact
    smooth = F.softmax(scores*(math.log(2)/64),dim=-1) @ v
    return ste(smooth,exact)


class Model(nn.Module):
    def __init__(self, shared=False):
        super().__init__()
        self.embedding = nn.Parameter(torch.randn(VOCAB,RANK)*0.21)
        self.entry = nn.Parameter(torch.randn(WIDTH,RANK)*0.21)
        self.exit = nn.Parameter(torch.randn(RANK,WIDTH)*0.21)
        shapes = ((WIDTH,WIDTH),)*4+((FF,WIDTH),(WIDTH,FF))
        self.shared = shared
        if shared:
            self.groups = nn.ModuleList(nn.ParameterDict({
                name:nn.Parameter(torch.randn(*shape)*0.21) for name,shape in zip(PROJECTIONS[:4],shapes[:4])
            }) for _ in range(LAYERS//2))
            self.feed_forward = nn.ParameterDict({
                name:nn.Parameter(torch.randn(*shape)*0.21) for name,shape in zip(PROJECTIONS[4:],shapes[4:])
            })
        else:
            self.blocks = nn.ModuleList(nn.ParameterDict({
                name:nn.Parameter(torch.randn(*shape)*0.21) for name,shape in zip(PROJECTIONS,shapes)
            }) for _ in range(LAYERS))

    def weights(self):
        def quantized(w):
            return ste(w,ternary(w))
        if self.shared:
            ff = {name:quantized(w) for name,w in self.feed_forward.items()}
            groups = [{**{name:quantized(w) for name,w in module.items()},**ff} for module in self.groups]
            blocks = [groups[layer//2] for layer in range(LAYERS)]
        else:
            blocks = [{name:quantized(w) for name,w in module.items()} for module in self.blocks]
        return quantized(self.embedding),quantized(self.entry),quantized(self.exit),blocks

    def forward(self,tokens):
        emb,entry,exit_weights,blocks = self.weights()
        positions = torch.arange(tokens.shape[1],device=tokens.device)
        causal = positions[:,None]>=positions
        x = project("in",8*emb[tokens],entry)+position_encoding(positions,tokens.device)
        for block in blocks:
            def linear(name,features):
                return project(name,features,block[name])
            q,k,v = (linear(name,x).unflatten(-1,(HEADS,64)).transpose(1,2) for name in ("q","k","v"))
            context = attention(q,k,v,causal).transpose(1,2).flatten(-2)
            mixed = quantize(x+linear("o",context))
            x = quantize(mixed+linear("ff_out",linear("ff_in",mixed).clamp_min(0)))
        return project("head",project("out",x,exit_weights),emb)


def load_shared_export(path, device, *, trainable=False):
    from m2s.codegen_kv260 import shared_5m_weights

    configure_shared()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["shifts"] != SHIFTS:
        raise ValueError("Unexpected shifts in the shared checkpoint")
    entry,groups,ff,exit_weights,embedding = shared_5m_weights(payload)
    model = Model(shared=True)
    tensors = {"entry":entry,"exit":exit_weights,"embedding":embedding}
    tensors.update({f"groups.{i}.{name}":m for i,g in enumerate(groups) for name,m in g.items()})
    tensors.update({f"feed_forward.{name}":m for name,m in ff.items()})
    scale = 0.21 if trainable else 1.0
    model.load_state_dict({name:torch.tensor(m,dtype=torch.float32)*scale for name,m in tensors.items()})
    return model.to(device)


def greedy(model,prompt,steps):
    emb,entry,exit_weights,blocks = model.weights()
    batch,prefix = prompt.shape
    length = prefix+steps-1
    keys = torch.empty((LAYERS,batch,HEADS,length,64),device=prompt.device)
    values = torch.empty_like(keys)
    positions = position_encoding(torch.arange(length,device=prompt.device),prompt.device)
    feeds,logits,output = [],[],[]
    for pos in range(length):
        token = prompt[:,pos] if pos < prefix else output[-1]
        x = project("in",8*emb[token],entry)+positions[pos]
        for i,block in enumerate(blocks):
            def linear(name,features):
                return project(name,features,block[name])
            q,k,v = (linear(name,x).reshape(batch,HEADS,1,64) for name in ("q","k","v"))
            keys[i,:,:,pos:pos+1] = k
            values[i,:,:,pos:pos+1] = v
            context = attention(q,keys[i,:,:,:pos+1],values[i,:,:,:pos+1]).reshape(batch,WIDTH)
            mixed = quantize(x+linear("o",context))
            x = quantize(mixed+linear("ff_out",linear("ff_in",mixed).clamp_min(0)))
        scores = project("head",project("out",x,exit_weights),emb)
        feeds.append(token)
        logits.append(scores)
        output.append(scores.argmax(dim=-1))
    return [torch.stack(seq,dim=1) for seq in (feeds,logits,output)]


def evaluate(model,tokenizer,valid,destination,steps,sha):
    device = next(model.parameters()).device
    prefix,completion = (16,81) if model.shared else (12,48)
    eligible = [story for story in valid if len(story)>=prefix+completion]
    samples_count = 2 if model.shared else 32
    selected = eligible[::len(eligible)//samples_count][:samples_count]
    prompt = torch.tensor([story[:prefix] for story in selected],device=device)
    reference = torch.tensor([story[prefix:prefix+completion] for story in selected],device=device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = perf_counter()
    inputs,logits,tokens = greedy(model,prompt,completion)
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = perf_counter()-started
    for group,expected in zip(inputs.split(8),logits.split(8)):
        assert torch.equal(model(group),expected)
    gold = tokens[:,prefix-1:]
    samples = [{"prompt":tokenizer.decode(a), "generated":tokenizer.decode(a+b)[len(tokenizer.decode(a)):]}
               for a,b in zip(prompt.tolist(),gold.tolist())]
    characters = sum(len(sample["generated"]) for sample in samples)
    corrected = (gold==reference).all(dim=1).sum().item()
    windows = torch.tensor([s[:97] for s in valid if len(s)>=97][:128],device=device)
    loss = sum(F.cross_entropy((model(w[:,:-1])/LOGIT_SCALE).flatten(0,1),
                               w[:,1:].flatten(),reduction="sum").item() for w in windows.split(8))
    ppl = math.exp(loss/(windows.shape[0]*96))
    tasks = [{"prompt_length":prefix,"frames":[{"token":t,"logits":l,"next_token":n}
              for t,l,n in zip(a,b,c)]} for a,b,c in zip(inputs.tolist(),logits.to(torch.int16).tolist(),tokens.tolist())]
    if model.shared:
        stress = tasks.pop()
        corrected = int((gold[0]==reference[0]).all())
        characters = len(samples[0]["generated"])
    else:
        long_story = [token for story in valid[-8:] for token in story][:CONTEXT]
        stress_input = torch.tensor([long_story],device=device)
        stress_logits = model(stress_input)[0]
        stress = {"prompt_length":CONTEXT,"frames":[{"token":t,"logits":l,"next_token":n}
                  for t,l,n in zip(long_story,stress_logits.to(torch.int16).tolist(),stress_logits.argmax(dim=-1).tolist())]}
    metrics = {"dataset":"roneneldan/TinyStories V2 GPT-4","revision":REVISION,"corpus_sha256":sha,
               "steps":steps,"perplexity":ppl,"validation_tokens":windows.shape[0]*96,
               "completion_prompts":len(tasks),
               "generated_tokens":len(tasks)*completion,
               "generated_characters":characters,"pytorch_seconds":seconds,"samples":samples[:4]}
    if not model.shared:
        metrics["completion_exact_matches"] = corrected
    destination.mkdir(parents=True,exist_ok=True)
    tokenizer.save(str(destination/"tokenizer.json"))
    (destination/"weights.json").write_text(json.dumps(export_weights(model),separators=(",",":"))+"\n",encoding="utf-8")
    with gzip.open(destination/"trajectory.json.gz","wt",encoding="utf-8",compresslevel=4) as stream:
        json.dump({"tasks":tasks,"stress":stress},stream,separators=(",",":"))
    metrics["fixture_sha256"] = {}
    for name in ("weights.json","tokenizer.json","trajectory.json.gz"):
        data = (destination/name).read_bytes()
        metrics["fixture_sha256"][name] = sha256(data.replace(b"\r\n",b"\n") if name.endswith(".json") else data).hexdigest()
    (destination/"metrics.json").write_text(json.dumps(metrics,separators=(",",":"))+"\n",encoding="utf-8")
    print(json.dumps(metrics,indent=2),flush=True)


def export_weights(model):
    import base64

    emb,entry,exit_weights,blocks = model.weights()
    device = emb.device

    def packed(w):
        encoded = (w.to(torch.int8)&3).flatten()
        encoded = torch.where(encoded==3,2,encoded).to(torch.int32).reshape(-1,4)
        return base64.b64encode(bytes((encoded << torch.tensor([0,2,4,6],device=device)).sum(dim=1).tolist())).decode("ascii")

    weights = {"model_type":"kv260_bpe","vocabulary_size":VOCAB,"width":WIDTH,"heads":HEADS,
               "ff_width":FF,"max_seq":CONTEXT,"rank":RANK,"embedding":packed(emb),
               "entry":packed(entry),"exit":packed(exit_weights),
               "shifts":SHIFTS,"bucket_shift":BUCKET_SHIFT}
    if model.shared:
        weights.update(model_type="shared_5m",layers=LAYERS,
                       attention_groups=[{name:packed(b[name]) for name in PROJECTIONS[:4]}
                                         for b in blocks[::2]],
                       shared_ff={name:packed(blocks[0][name]) for name in PROJECTIONS[4:]})
    else:
        weights["layers"] = [{name:packed(w) for name,w in b.items()} for b in blocks]
    return weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile",choices=("compact","shared_5m"),default="compact")
    parser.add_argument("--steps",type=int)
    parser.add_argument("--cache",type=Path,default=Path("build/kv260_bpe_corpus"))
    parser.add_argument("--output",type=Path)
    parser.add_argument("--init-weights",type=Path,help="Warm-start from the shared ternary export and its tokenizer")
    parser.add_argument("--init-state",type=Path,help="Continue from best.pt with a fresh optimizer and schedule")
    parser.add_argument("--checkpoint-every",type=int,default=500)
    parser.add_argument("--target-ppl",type=float)
    parser.add_argument("--lr",type=float)
    args = parser.parse_args()
    shared = args.profile == "shared_5m"
    if shared:
        configure_shared()
    if (args.init_weights or args.target_ppl is not None) and (not shared or not args.output):
        parser.error("Shared checkpoint continuation requires --profile shared_5m and an explicit --output")
    if args.init_state and not args.init_weights:
        parser.error("--init-state requires --init-weights for the exported model and tokenizer")
    if args.checkpoint_every < 1 or (args.target_ppl is not None and args.target_ppl <= 1):
        parser.error("Expected a positive checkpoint interval and a perplexity target above 1")
    steps = args.steps if args.steps is not None else (4000 if shared else 16000)
    destination = args.output or Path(__file__).resolve().parent/("shared_5m" if shared else "bpe")
    torch.set_num_threads(6)
    torch.manual_seed(21043)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.cache.mkdir(parents=True,exist_ok=True)
    train,train_sha = get_split(args.cache,"train")
    valid,valid_sha = get_split(args.cache,"valid")
    tokenizer = Tokenizer.from_file(str(args.init_weights.with_name("tokenizer.json"))) if args.init_weights else None
    tokenizer,data,validation = tokenize(args.cache,train[:70000],valid,tokenizer)
    del train,valid
    # Keep the flattened corpus in CPU memory so training uses the CUDA memory for activations.
    initial = torch.load(args.init_state,map_location="cpu",weights_only=True) if args.init_state else None
    if initial:
        model = Model(shared=True).to(device)
        model.load_state_dict(initial["model"])
    else:
        model = load_shared_export(args.init_weights,device,trainable=True) if args.init_weights else Model(shared=shared).to(device)
    step_offset = initial["steps"] if initial else 0
    if shared:
        assert sum(parameter.numel() for parameter in model.parameters()) == 4_915_200
    lr = args.lr if args.lr is not None else (0.0006 if args.init_weights else 0.0012)
    optim = torch.optim.AdamW(model.parameters(),lr=lr,fused=device.type=="cuda")
    offsets = torch.arange(97 if args.init_weights else 65 if shared else 97)
    monitor = args.init_weights is not None or args.target_ppl is not None
    if monitor:
        destination.mkdir(parents=True,exist_ok=True)
        windows = torch.tensor([s[:97] for s in validation if len(s)>=97][:128],device=device)
        best = initial["monitor_perplexity"] if initial else math.inf
        if initial:
            torch.save(initial,destination/"best.pt")
    if steps < 1:
        parser.error("--steps must be positive")
    for i in range(steps):
        indexes = torch.randint(len(data)-len(offsets),(24 if shared else 32,1))+offsets
        seq = data[indexes].to(device=device,dtype=torch.long)
        rate = min(1,(i+1)/100)*(0.15+0.85*(1+math.cos(math.pi*i/steps))/2)
        optim.param_groups[0]["lr"] = lr*rate
        optim.zero_grad(set_to_none=True)
        scores = model(seq[:,:-1])/LOGIT_SCALE
        loss = F.cross_entropy(scores.flatten(0,1),seq[:,1:].flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        optim.step()
        if (i+1)%250 == 0:
            print(f"{device} step {step_offset+i+1}/{step_offset+steps}, QAT loss {loss.item():.3f}",flush=True)
        if monitor and ((i+1)%args.checkpoint_every == 0 or i+1 == steps):
            with torch.no_grad():
                torch.set_float32_matmul_precision("highest")
                nll = sum(F.cross_entropy((model(w[:,:-1])/LOGIT_SCALE).flatten(0,1),
                              w[:,1:].flatten(),reduction="sum").item() for w in windows.split(8))
                ppl = math.exp(nll/(windows.shape[0]*96))
                torch.set_float32_matmul_precision("high")
                print(f"step {step_offset+i+1}: validation monitor PPL {ppl:.3f}",flush=True)
                if ppl < best:
                    best = ppl
                    temporary = destination/"best.tmp"
                    torch.save({"model":model.state_dict(),"steps":step_offset+i+1,"monitor_perplexity":ppl},temporary)
                    temporary.replace(destination/"best.pt")
            if args.target_ppl is not None and best < args.target_ppl:
                break
    with torch.no_grad():
        torch.set_float32_matmul_precision("highest")
        if monitor:
            checkpoint = torch.load(destination/"best.pt",map_location=device,weights_only=True)
            model.load_state_dict(checkpoint["model"])
            steps = checkpoint["steps"]
        evaluate(model.eval(),tokenizer,validation,destination,steps,{"train":train_sha,"valid":valid_sha})


if __name__ == "__main__":
    main()
