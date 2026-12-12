# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Train and export the streamed KV260 reference on WikiText-2 raw text."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import string
from time import perf_counter
from urllib.request import urlopen

import torch
from torch import nn
from torch.nn import functional as F


REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
CORPUS = f"https://huggingface.co/datasets/Salesforce/wikitext/resolve/{REVISION}/wikitext-2-raw-v1"
VOCAB = "\n " + string.ascii_lowercase + string.digits + string.punctuation[:26]
WIDTH, HEADS, FF, LAYERS, CONTEXT = 64, 4, 128, 2, 512
BUCKET_SHIFT, LOGIT_SCALE = 4, 4
PROJECTIONS = ("q", "k", "v", "o", "ff_in", "ff_out")
SHIFTS = {"q":2, "k":2, "v":2, "o":3, "ff_in":3, "ff_out":4, "head":2}
SHAPES = ((WIDTH,WIDTH),)*4 + ((FF,WIDTH),(WIDTH,FF))


def read_split(cache, split):
    import pyarrow.parquet as parquet

    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{split}-00000-of-00001.parquet"
    if not path.is_file():
        with urlopen(f"{CORPUS}/{path.name}", timeout=60) as stream:
            payload = stream.read()
        if not payload.startswith(b"PAR1") or not payload.endswith(b"PAR1"):
            raise RuntimeError(f"Invalid WikiText-2 Parquet download for {split}")
        path.write_bytes(payload)
    text = "".join(parquet.read_table(path, columns=["text"])["text"].to_pylist()).lower()
    indexes = {c:i for i,c in enumerate(VOCAB)}
    tokens = torch.tensor([indexes.get(c,1) for c in text], dtype=torch.long)
    return tokens,sha256(path.read_bytes()).hexdigest()


def ste(x, target):
    return target.detach() + (x-x.detach())


def ternary(x):
    return (x >= 0.28).to(x.dtype) - (x <= -0.28).to(x.dtype)


def quantize(x):
    return ste(x,x.floor().clamp(-128,127))


def position_encoding(positions):
    return 2*((positions[...,None] >> (torch.arange(WIDTH) % 9)) & 1)-1


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.ParameterDict({name: nn.Parameter(torch.randn(*shape)*0.24)
                                         for name,shape in zip(PROJECTIONS,SHAPES)})

    def forward(self,x,causal):
        def project(name,features):
            w = self.weights[name]
            return quantize(F.linear(features,ste(w,ternary(w)))/(1 << SHIFTS[name]))

        q,k,v = (project(name,x).unflatten(-1,(HEADS,16)).transpose(1,2) for name in ("q","k","v"))
        scores = (q @ k.transpose(-1,-2))/4
        scores = ste(scores,scores.floor()).masked_fill(~causal,-1e6)
        detached = scores.detach()
        bucket = ((detached.amax(dim=-1,keepdim=True)-detached)/(1 << BUCKET_SHIFT)).floor().clamp(0,8).to(torch.int32)
        numerator = (128 >> bucket).to(x.dtype)*causal
        exact = ((numerator @ v)/numerator.sum(dim=-1,keepdim=True)).floor().clamp(-128,127)
        smooth = F.softmax(scores*(math.log(2)/(1 << BUCKET_SHIFT)),dim=-1) @ v
        mixed = quantize(x+project("o",ste(smooth,exact).transpose(1,2).flatten(-2)))
        return quantize(mixed+project("ff_out",project("ff_in",mixed).clamp(min=0)))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Parameter(torch.randn(len(VOCAB),WIDTH)*2)
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.head = nn.Parameter(torch.randn(len(VOCAB),WIDTH)*0.24)

    def forward(self,tokens):
        embedding = ste(self.embedding,self.embedding.round().clamp(-8,7))
        position = torch.arange(tokens.shape[-1])
        x = embedding[tokens]+position_encoding(position)
        causal = position[:,None]>=position
        for block in self.blocks:
            x = block(x,causal)
        return quantize(F.linear(x,ste(self.head,ternary(self.head)))/(1 << SHIFTS["head"]))


def greedy(embedding,layers,head,prompts,generated):
    batches,prefix=prompts.shape
    total=prefix+generated
    keys = torch.empty((LAYERS,batches,HEADS,total,16),dtype=torch.int32)
    values = torch.empty_like(keys)
    history, logits, answers = [],[],[]

    def project(name,x,w):
        return ((x @ w.T) >> SHIFTS[name]).clamp(-128,127)

    for pos in range(total):
        token = prompts[:,pos] if pos<prefix else answers[-1]
        x = embedding[token] + position_encoding(torch.tensor(pos)).to(torch.int32)
        for index,layer in enumerate(layers):
            q,k,v = (project(name,x,layer[name]).reshape(batches,HEADS,16) for name in ("q","k","v"))
            keys[index,:,:,pos]=k
            values[index,:,:,pos]=v
            score = ((keys[index,:,:,:pos+1]*q[:,:,None,:]).sum(dim=-1) >> 2)
            exp = 128 >> ((score.amax(dim=-1,keepdim=True)-score) >> BUCKET_SHIFT).clamp(0,8)
            numerator = (exp[...,None]*values[index,:,:,:pos+1]).sum(dim=-2)
            context = torch.div(numerator,exp.sum(dim=-1,keepdim=True),rounding_mode="floor").to(torch.int32)
            mixed = (x+project("o",context.reshape(batches,WIDTH),layer["o"])).clamp(-128,127)
            ff = project("ff_in",mixed,layer["ff_in"]).clamp(min=0)
            x = (mixed+project("ff_out",ff,layer["ff_out"])).clamp(-128,127)
        score = project("head",x,head)
        history.append(token)
        logits.append(score)
        answers.append(score.argmax(dim=-1))
    return torch.stack(history,dim=1),torch.stack(logits,dim=1),torch.stack(answers,dim=1)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=Path("build/kv260_corpus"))
    parser.add_argument("--output",type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument("--steps",type=int,default=2200)
    args=parser.parse_args()
    if args.steps<1:
        parser.error("--steps must be positive")
    torch.set_num_threads(4)
    torch.manual_seed(4821)
    train, train_sha = read_split(args.cache,"train")
    valid, valid_sha = read_split(args.cache,"validation")
    model=Model()
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.0025)
    offsets=torch.arange(48)
    for step in range(args.steps):
        start=torch.randint(len(train)-len(offsets),(32,))
        indexes=start[:,None]+offsets
        optimizer.zero_grad(set_to_none=True)
        scores=model(train[indexes])/LOGIT_SCALE
        loss=F.cross_entropy(scores.flatten(0,1),train[indexes+1].flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        optimizer.step()
        if (step+1)%500==0:
            print(f"step {step+1}, training loss {loss.item():.3f}",flush=True)

    with torch.no_grad():
        model.eval()
        embedding=model.embedding.round().clamp(-8,7).to(torch.int32)
        layers=[{name:ternary(w).to(torch.int32) for name,w in layer.weights.items()} for layer in model.blocks]
        head=ternary(model.head).to(torch.int32)
        gen=torch.Generator().manual_seed(3187)
        # Fixed non-overlapping validation windows, sampled without replacement.
        starts=128*torch.randperm((len(valid)-1)//128,generator=gen)
        prompt,continuation=32,64
        prompts=valid[starts[:32,None]+torch.arange(prompt)]
        reference=valid[starts[:32,None]+torch.arange(prompt,prompt+continuation)]
        started=perf_counter()
        inputs,logits,prediction=greedy(embedding,layers,head,prompts,continuation)
        reference_seconds=perf_counter()-started
        assert torch.equal(logits,model(inputs).to(torch.int32))
        val_indexes=starts[:128,None]+torch.arange(128)
        val_inputs=valid[val_indexes]
        val_labels=valid[val_indexes+1].flatten()
        val_logits=torch.cat([model(b) for b in val_inputs.split(8)]).reshape(-1,len(VOCAB))
        free=prediction[:,prompt-1:prompt-1+continuation]
        tasks=[]
        for i in range(32):
            frames=[{"token":int(t),"logits":l.tolist(),"next_token":int(n)}
                    for t,l,n in zip(inputs[i],logits[i],prediction[i])]
            tasks.append({"prompt_length":prompt,"frames":frames})
        stress_start=starts[32:][starts[32:]+CONTEXT<=len(valid)][0]
        stress_prompt=valid[stress_start+torch.arange(CONTEXT-1)].unsqueeze(0)
        a,b,c=greedy(embedding,layers,head,stress_prompt,1)
        assert torch.equal(b,model(a).to(torch.int32))
        stress={"prompt_length":CONTEXT-1,"frames":[{"token":int(t),"logits":l.tolist(),"next_token":int(n)}
                for t,l,n in zip(a[0],b[0],c[0])]}
        samples=[{"prompt":"".join(VOCAB[t] for t in prompts[i]),"generated":"".join(VOCAB[t] for t in free[i])}
                 for i in range(3)]
        metrics={"dataset":"Salesforce/wikitext wikitext-2-raw-v1","revision":REVISION,"corpus_files_sha256":{
                     "train":train_sha,"validation":valid_sha},"steps":args.steps,"eval_tokens":len(val_labels),
                 "validation_perplexity":F.cross_entropy(val_logits/LOGIT_SCALE,val_labels).exp().item(),
                 "validation_next_token_accuracy":(val_logits.argmax(dim=-1)==val_labels).float().mean().item(),
                 "completion_exact_matches":int((free==reference).all(dim=1).sum()),"completion_prompts":32,
                 "generated_characters":32*continuation,"pytorch_decode_seconds_batched":reference_seconds,
                 "samples":samples}
    model_json={"model_type":"kv260_transformer","vocabulary":VOCAB,"width":WIDTH,"heads":HEADS,"ff_width":FF,
                "max_seq":CONTEXT,"embedding":embedding.tolist(),"layers":[{k:v.tolist() for k,v in m.items()} for m in layers],
                "head":head.tolist(),"shifts":SHIFTS,"bucket_shift":BUCKET_SHIFT}
    args.output.mkdir(parents=True,exist_ok=True)
    for name,obj in (("weights",model_json),("trajectory",{"tasks":tasks,"stress":stress}),("metrics",metrics)):
        (args.output/f"{name}.json").write_text(json.dumps(obj,separators=(",", ":"))+"\n",encoding="utf-8")
    print(json.dumps(metrics,indent=2),flush=True)


if __name__=="__main__":
    main()
