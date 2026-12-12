# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Train a one-block causal character Transformer with integer-forward QAT."""

import argparse
import json
import math
from pathlib import Path
import random

import torch
from torch import nn
from torch.nn import functional as F


VOCAB = " abcdefghijklmnopqrstuvwxyz.,!?\n"
WIDTH, FF, LENGTH, BUCKET_SHIFT = 16, 32, 128, 5
PROJECTIONS = ("q", "k", "v", "o", "ff_in", "ff_out", "head")
SHAPES = [(WIDTH, WIDTH)] * 4 + [(FF, WIDTH), (WIDTH, FF), (len(VOCAB), WIDTH)]


def corpus(seed, count):
    rng = random.Random(seed)
    objects = ("red boat", "blue kite", "white bird", "green leaf", "small cloud", "bright moon")
    verbs = ("moves", "rests", "drifts", "turns", "waits")
    locations = ("by the bridge", "above the trees", "in the rain", "near the river")
    return "".join(f"a {rng.choice(objects)} {rng.choice(verbs)} {rng.choice(locations)}.\n" for _ in range(count))


def ste(x, exact):
    return exact.detach() + (x - x.detach())


def ternary(x):
    return (x >= 0.3).to(x.dtype) - (x <= -0.3).to(x.dtype)


def sat(x):
    return x.clamp(-128, 127)


def quantize(x):
    return ste(x, sat(x.floor()))


def position_encoding(positions):
    return 2 * ((positions[..., None] >> (torch.arange(WIDTH) % 7)) & 1) - 1


class TinyTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Parameter(torch.randn(len(VOCAB), WIDTH) * 2)
        self.projections = nn.ParameterDict({name: nn.Parameter(torch.randn(*shape) * 0.3)
                                             for name, shape in zip(PROJECTIONS, SHAPES)})

    def forward(self, tokens):
        weights = {name: ste(w, ternary(w)) for name, w in self.projections.items()}
        embedding = ste(self.embedding, self.embedding.round().clamp(-8, 7))
        positions = torch.arange(tokens.shape[-1])
        x = embedding[tokens] + position_encoding(positions)

        def project(name, features):
            return quantize(F.linear(features, weights[name]) / 2)

        q, k, v = (project(name, x) for name in ("q", "k", "v"))
        scores = (q @ k.transpose(-1, -2)) / 4
        scores = ste(scores, scores.floor())
        causal = positions[:, None] >= positions
        masked = scores.masked_fill(~causal, -1e6)
        distant = masked.detach().amax(dim=-1, keepdim=True) - masked.detach()
        bucket = (distant / (1 << BUCKET_SHIFT)).floor().clamp(0, 8).to(torch.int32)
        weights_i = (128 >> bucket).to(x.dtype) * causal
        exact = ((weights_i @ v) / weights_i.sum(dim=-1, keepdim=True)).floor()
        smooth = F.softmax(masked * (math.log(2) / (1 << BUCKET_SHIFT)), dim=-1) @ v
        context = ste(smooth, sat(exact))
        mixed = quantize(x + project("o", context))
        hidden = project("ff_in", mixed).clamp(min=0)
        return project("head", quantize(mixed + project("ff_out", hidden)))


def integer_rollout(embedding, weights, prompt, model):
    rows, keys, values = [], [], []

    def project(name, x):
        return sat((weights[name] @ x) >> 1)

    for position in range(LENGTH):
        token = prompt[position] if position < len(prompt) else rows[-1]["next_token"]
        x = embedding[token] + position_encoding(torch.tensor(position)).to(torch.int32)
        q = project("q", x)
        keys.append(project("k", x))
        values.append(project("v", x))
        scores = (torch.stack(keys) @ q) >> 2
        weights_i = 128 >> ((scores.max() - scores) >> BUCKET_SHIFT).clamp(0, 8)
        context = sat(torch.div(weights_i @ torch.stack(values), weights_i.sum(), rounding_mode="floor"))
        mixed = sat(x + project("o", context))
        hidden = project("ff_in", mixed).clamp(min=0)
        logits = project("head", sat(mixed + project("ff_out", hidden)))
        rows.append({"token": token, "logits": logits.tolist(), "next_token": int(logits.argmax())})
    full = model(torch.tensor([row["token"] for row in rows]))
    assert torch.equal(full.to(torch.int32), torch.tensor([row["logits"] for row in rows]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--steps", type=int, default=650)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    torch.set_num_threads(2)
    torch.manual_seed(1827)
    train, test = (torch.tensor([VOCAB.index(c) for c in corpus(seed, count)])
                   for seed, count in ((137, 450), (954, 80)))
    model = TinyTransformer()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    offsets = torch.arange(32)
    for _ in range(args.steps):
        batch = torch.randint(len(train) - len(offsets), (32,))[:, None] + offsets
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(train[batch]).flatten(0, 1) / 4, train[batch + 1].flatten())
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        sample = test[:(len(test)-1)//32*32].reshape(-1, 32)
        labels = test[1:1+sample.numel()]
        logits = model(sample).reshape(-1, len(VOCAB))
        metrics = {"heldout_tokens": len(labels), "steps": args.steps,
                   "heldout_accuracy": (logits.argmax(-1) == labels).float().mean().item(),
                   "heldout_perplexity": F.cross_entropy(logits/4, labels).exp().item()}
        weights = {name: ternary(w).to(torch.int32) for name, w in model.projections.items()}
        embedding = model.embedding.round().clamp(-8, 7).to(torch.int32)
        prompt = [VOCAB.index(c) for c in "a red boat "]
        rollout = integer_rollout(embedding, weights, prompt, model)
    exported = {"model_type": "tiny_transformer", "max_seq": LENGTH, "width": WIDTH, "ff_width": FF,
                "vocabulary": VOCAB, "embedding": embedding.tolist(),
                "projections": {name: w.tolist() for name, w in weights.items()}}
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in (("weights", exported), ("trajectory", {"prompt_length": len(prompt), "frames": rollout}),
                       ("metrics", metrics)):
        (args.output / f"{name}.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
