# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Export a deterministic ternary MLP fixture and its PyTorch integer outputs."""

import json
from pathlib import Path

import torch
from torch import nn


HERE = Path(__file__).resolve().parent
SHIFTS = (2, 3)
VECTOR_COUNT = 100


class TernaryMLP(nn.Module):
    def __init__(self):
        super().__init__()
        rng = torch.Generator().manual_seed(158)
        for name, shape in (("w1", (64, 64)), ("w2", (32, 64))):
            weight = torch.randn(shape, generator=rng)
            ternary = (weight / weight.abs().mean()).round().clamp(-1, 1)
            self.register_buffer(name, ternary.to(torch.int32))

    def forward(self, inputs):
        hidden = ((inputs @ self.w1.T) >> SHIFTS[0]).clamp(0, 15)
        return ((hidden @ self.w2.T) >> SHIFTS[1]).clamp(-8, 7)


@torch.inference_mode()
def main():
    model = TernaryMLP().eval()
    directed = torch.tensor([
        [0] * 64,
        [-8] * 64,
        [7] * 64,
        [-8, 7] * 32,
        [7, -8] * 32,
        list(range(-8, 8)) * 4,
        [-8] + [0] * 63,
        [0] * 63 + [7],
    ], dtype=torch.int32)
    rng = torch.Generator().manual_seed(159)
    random = torch.randint(-8, 8, (VECTOR_COUNT - len(directed), 64),
                           generator=rng, dtype=torch.int32)
    inputs = torch.cat((directed, random))
    outputs = model(inputs)
    assert outputs.shape == (VECTOR_COUNT, 32)
    assert {-8, 0, 7} <= set(outputs.flatten().tolist())

    layers = [model.w1.tolist(), model.w2.tolist()]
    vectors = [dict(input=x, output=y) for x, y in zip(inputs.tolist(), outputs.tolist())]
    weights = {"layers": layers, "right_shifts": SHIFTS}
    (HERE / "weights.json").write_text(json.dumps(weights, indent=2) + "\n", encoding="utf-8")
    (HERE / "golden_vectors.json").write_text(
        "[\n" + ",\n".join("  " + json.dumps(vector) for vector in vectors) + "\n]\n",
        encoding="utf-8",
    )
    zeros = sum(row.count(0) for layer in layers for row in layer)
    total = sum(len(row) for layer in layers for row in layer)
    print(f"PyTorch {torch.__version__}: exported {VECTOR_COUNT} vectors, "
          f"{total:,} ternary weights ({zeros:,} zeros)")


if __name__ == "__main__":
    main()
