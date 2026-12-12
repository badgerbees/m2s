# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Train a ternary CartPole policy with quantization-aware imitation learning."""

import json
from pathlib import Path

import gymnasium as gym
import torch
from torch import nn
from torch.nn import functional as F


OUTPUT = Path(__file__).resolve().parent / "robotics"
SHIFTS = (1, 2)
SCALES = torch.tensor([12, 6, 85, 13]) * torch.linspace(0.55, 3.6, 16)[:, None]
SENSOR_HZ = 500


def quantize(observations):
    return (observations[..., None, :] * SCALES).flatten(-2).round().clamp(-8, 7)


def teacher_gain():
    # Upright linearization of the CartPole dynamics, discretized at 50 Hz.
    mass, offset, gravity = 1.1, 0.05, 9.8
    denominator = 0.5 * (4 / 3 - 0.1 / mass)
    angular = gravity / denominator
    torque = -1 / (mass * denominator)
    a = torch.eye(4, dtype=torch.float64)
    a[0, 1] += 0.02
    a[1, 2] -= 0.02 * offset / mass * angular
    a[2, 3] += 0.02
    a[3, 2] += 0.02 * angular
    b = 0.02 * torch.tensor([[0], [1 / mass - offset / mass * torque], [0], [torque]],
                            dtype=torch.float64)
    q = torch.diag(torch.tensor([1, 1, 15, 1], dtype=torch.float64))
    p = q
    for _ in range(1000):
        gain = b.T @ p @ a / (0.1 + b.T @ p @ b)
        p = q + a.T @ p @ (a - b @ gain)
    return -gain.flatten().float()


def samples(env, gain):
    rng = torch.Generator().manual_seed(290)
    dataset, actions = [], []
    for seed in range(96):
        observation, _ = env.reset(seed=seed)
        for _ in range(240):
            state = torch.tensor(observation)
            teacher = int(state @ gain > 0)
            dataset.append(state)
            actions.append(teacher)
            explore = torch.rand((), generator=rng).item() < 0.08
            observation, _, terminated, truncated, _ = env.step(1 - teacher if explore else teacher)
            if terminated or truncated:
                break
    return quantize(torch.stack(dataset)), torch.tensor(actions)


def ste(value, quantized):
    return value + (quantized - value).detach()


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        for name, rows, fan_in in (("w1", 64, 12), ("w2", 32, 12)):
            self.register_parameter(name, nn.Parameter(torch.randn(rows, 64) * 0.55))
            indices = torch.rand(rows, 64).argsort(dim=1)[:, :fan_in]
            self.register_buffer(name + "_mask", torch.zeros(rows, 64).scatter_(1, indices, 1))

    def ternary(self):
        weights = []
        for value, mask in ((self.w1, self.w1_mask), (self.w2, self.w2_mask)):
            clamped = value.clamp(-1, 1)
            weights.append(ste(clamped, clamped.round()) * mask)
        return weights

    def forward(self, inputs):
        w1, w2 = self.ternary()
        hidden = (inputs @ w1.T / (1 << SHIFTS[0])).clamp(0, 15)
        hidden = ste(hidden, hidden.floor())
        output = (hidden @ w2.T / (1 << SHIFTS[1])).clamp(-8, 7)
        return ste(output, output.floor())


def logits(output):
    return output.unflatten(-1, (2, 16)).sum(-1)


def infer(inputs, layers):
    hidden = ((inputs @ layers[0].T) >> SHIFTS[0]).clamp(0, 15)
    return ((hidden @ layers[1].T) >> SHIFTS[1]).clamp(-8, 7)


@torch.inference_mode()
def rollout(env, layers, seed, record=False):
    observation, _ = env.reset(seed=seed)
    frames = []
    reward = 0
    while True:
        inputs = quantize(torch.tensor(observation)).to(torch.int32)
        output = infer(inputs, layers)
        action = int(logits(output).argmax())
        if record and len(frames) < 200:
            frames.append({"input": inputs.tolist(), "output": output.tolist(),
                           "observation": observation.tolist(), "action": action})
        observation, step_reward, terminated, truncated, _ = env.step(action)
        reward += step_reward
        if terminated or truncated:
            return int(reward), frames


def main():
    torch.manual_seed(71)
    torch.set_num_threads(2)
    env = gym.make("CartPole-v1")
    gain = teacher_gain()
    inputs, labels = samples(env, gain)
    policy = Policy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.008)
    best = None
    for epoch in range(1, 66):
        for batch in torch.randperm(len(inputs)).split(256):
            optimizer.zero_grad()
            scores = logits(policy(inputs[batch])) / 8
            loss = F.cross_entropy(scores, labels[batch])
            loss.backward()
            optimizer.step()
        if epoch % 5:
            continue
        with torch.no_grad():
            layers = [weight.to(torch.int32) for weight in policy.ternary()]
            val = [rollout(env, layers, seed)[0] for seed in range(400, 406)]
        print(f"Epoch {epoch}: validation returns {val}", flush=True)
        ranking = (sum(val), min(val))
        if best is None or ranking > best[0]:
            best = (ranking, epoch, layers)
        if min(val) == 500:
            break

    _, epoch, layers = best
    seeds = list(range(500, 520))
    rewards = [rollout(env, layers, seed)[0] for seed in seeds]
    env.close()
    # The policy receives and acts on every observation at the sensor rate.
    # Keep the standard 10-second episode horizon at the shorter integrator step.
    sensor = gym.make("CartPole-v1", max_episode_steps=10 * SENSOR_HZ)
    sensor.unwrapped.tau = 1 / SENSOR_HZ
    seed = seeds[0]
    reward, trajectory = rollout(sensor, layers, seed, record=True)
    sensor.close()
    if len(trajectory) != 200:
        raise RuntimeError("The trained policy did not sustain the held-out sensor rollout")
    accuracy = (logits(infer(inputs.to(torch.int32), layers)).argmax(-1) == labels).float().mean()
    metrics = {
        "task": "CartPole-v1", "training": "STE QAT with LQR teacher imitation",
        "epoch": epoch, "teacher_samples": len(inputs), "teacher_action_accuracy": float(accuracy),
        "evaluation_seeds": seeds, "episode_returns": rewards,
        "mean_return": sum(rewards) / len(rewards), "trajectory_seed": seed,
        "trajectory_hz": SENSOR_HZ, "trajectory_episode_limit": 10 * SENSOR_HZ,
        "trajectory_episode_return": reward, "trajectory_steps": len(trajectory),
        "nonzero_weights": [int(torch.count_nonzero(weight)) for weight in layers],
    }
    OUTPUT.mkdir(exist_ok=True)
    weights = {"layers": [weight.tolist() for weight in layers], "right_shifts": SHIFTS}
    (OUTPUT / "weights.json").write_text(json.dumps(weights, indent=2) + "\n", encoding="utf-8")
    (OUTPUT / "golden_trajectory.json").write_text(
        "[\n" + ",\n".join("  " + json.dumps(frame) for frame in trajectory) + "\n]\n",
        encoding="utf-8",
    )
    (OUTPUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
