# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Evaluate the deployed deadbands and export PyTorch replay references."""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import torch

from train_robotics_policy import OUTPUT, SENSOR_HZ, infer, logits, quantize


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-tau1", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    weights = [torch.tensor(layer, dtype=torch.int32)
               for layer in json.loads((OUTPUT / "weights.json").read_text())["layers"]]
    trajectory = json.loads((OUTPUT / "golden_trajectory.json").read_text())
    build = Path(__file__).resolve().parents[1] / "build/hw/ce"
    build.mkdir(parents=True, exist_ok=True)
    results = []
    for tau in (0, 1):
        held = torch.zeros(64, dtype=torch.int32)
        replay = []
        for frame in trajectory:
            inputs = torch.tensor(frame["input"], dtype=torch.int32)
            held = torch.where((inputs - held).abs() > tau, inputs, held)
            output = infer(held, weights).tolist()
            if tau == 0:
                assert output == frame["output"]
            replay.append({"input": frame["input"], "output": output})
        (build / f"trajectory_tau{tau}.json").write_text(json.dumps(replay) + "\n")
        if tau == 1 and args.export_tau1:
            args.export_tau1.write_text(
                "[\n" + ",\n".join("  " + json.dumps(frame) for frame in replay) + "\n]\n",
                encoding="utf-8",
            )
        returns = {}
        for hz, seeds in ((50, range(500, 520)), (SENSOR_HZ, [500])):
            env = gym.make("CartPole-v1", max_episode_steps=10 * hz)
            env.unwrapped.tau = 1 / hz
            returns[hz] = []
            for seed in seeds:
                observation, _ = env.reset(seed=seed)
                held = torch.zeros(64, dtype=torch.int32)
                reward = 0
                while True:
                    inputs = quantize(torch.tensor(observation)).to(torch.int32)
                    held = torch.where((inputs - held).abs() > tau, inputs, held)
                    action = int(logits(infer(held, weights)).argmax())
                    observation, gain, ended, limited, _ = env.step(action)
                    reward += gain
                    if ended or limited:
                        returns[hz].append(int(reward))
                        break
            env.close()
        results.append({"tau": tau, "returns_by_hz": returns})
    payload = json.dumps(results, indent=2) + "\n"
    (build / "survival.json").write_text(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
