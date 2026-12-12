# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Train a two-layer causal character MLP with integer-forward QAT."""

import argparse
import json
from pathlib import Path
import random

import torch
from torch import nn
from torch.nn import functional as F


VOCAB = " abcdefghijklmnopqrstuvwxyz.,!?\n"
CONTEXT = 10
HIDDEN = 512
SHIFTS = (1, 2)


def corpus(seed, count):
    rng = random.Random(seed)
    subjects = ("the river", "the garden", "the wind", "a cat", "a bird", "the lantern", "a boat")
    actions = ("moves", "waits", "shines", "rests", "turns", "drifts")
    places = ("by the bridge", "under the moon", "in the rain", "near the grass", "past the trees")
    times = ("at dawn", "before dusk", "after dark", "in the morning")
    return "".join(f"{rng.choice(subjects)} {rng.choice(actions)} {rng.choice(places)} {rng.choice(times)}.\n"
                   for _ in range(count))


def contexts(tokens):
    padded = F.pad(tokens, (CONTEXT, 0))
    return padded.unfold(0, CONTEXT, 1)[1:len(tokens)+1]


def features(context):
    return F.one_hot(context, len(VOCAB)).flatten(-2).to(torch.float32) * 7


def ste(x, quantized):
    return quantized.detach() + (x - x.detach())


def ternarize(w):
    return (w >= 0.09).to(w.dtype) - (w <= -0.09).to(w.dtype)


def rms_gain(x):
    energy = x.detach().square().sum(dim=-1, keepdim=True)
    exponent = sum(energy >= HIDDEN * cutoff for cutoff in (2, 8, 32, 128))
    return 2.0 ** (2 - exponent)


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Parameter(torch.randn(HIDDEN, CONTEXT * len(VOCAB)) * 0.08)
        self.second = nn.Parameter(torch.randn(len(VOCAB), HIDDEN) * 0.05)

    def forward(self, x):
        first, second = (ste(w, ternarize(w)) for w in (self.first, self.second))
        hidden = F.linear(x, first) / (1 << SHIFTS[0])
        hidden = ste(hidden, hidden.floor().clamp(0, 15))
        scaled = hidden * rms_gain(hidden)
        hidden = ste(scaled, scaled.floor().clamp(0, 15))
        scores = F.linear(hidden, second) / (1 << SHIFTS[1])
        return ste(scores, scores.floor().clamp(-128, 127))


def write_json(path, payload):
    path.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--steps", type=int, default=600)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    torch.set_num_threads(2)
    torch.manual_seed(812)
    train, heldout = (torch.tensor([VOCAB.index(c) for c in corpus(seed, count)])
                      for seed, count in ((812, 320), (925, 64)))
    x = features(contexts(train)[:-1])
    policy = Policy()
    opt = torch.optim.AdamW(policy.parameters(), lr=0.002)
    for _ in range(args.steps):
        batch = torch.randint(len(x), (128,))
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(policy(x[batch]) / 4, train[batch + 1])
        loss.backward()
        opt.step()

    with torch.no_grad():
        test = features(contexts(heldout)[:-1])
        logits = policy(test)
        tokens = logits.argmax(dim=1)
        matrices = [ternarize(w).to(torch.int32) for w in (policy.first, policy.second)]
        # Check the exact export with integer PyTorch operations independently of STE.
        hidden = ((test.to(torch.int32) @ matrices[0].T) >> SHIFTS[0]).clamp(0, 15)
        hidden = (hidden * rms_gain(hidden)).floor().to(torch.int32).clamp(0, 15)
        scores = ((hidden @ matrices[1].T) >> SHIFTS[1]).clamp(-128, 127)
        assert torch.equal(logits.to(torch.int32), scores)
        metrics = {"parameters": sum(w.numel() for w in matrices), "steps": args.steps,
                   "vocabulary": VOCAB, "context": CONTEXT, "heldout_tokens": len(test),
                   "heldout_accuracy": (tokens == heldout[1:]).float().mean().item(),
                   "heldout_perplexity": F.cross_entropy(logits / 4, heldout[1:]).exp().item()}
        rollout = [{"token": int(heldout[i]), "predicted": int(tokens[i]), "next": int(heldout[i+1]),
                    "input": test[i].to(torch.int32).tolist(), "output": scores[i].tolist()}
                   for i in range(128)]

    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "weights.json", {"layers": [w.tolist() for w in matrices],
                                             "right_shifts": SHIFTS, "rms_norm": True, "output_bits": 8,
                                             "input_encoding": "onehot7"})
    write_json(args.output / "trajectory.json", rollout)
    write_json(args.output / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
