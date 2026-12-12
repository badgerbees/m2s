# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

"""Write a same-policy comparison and retain the historical seeded measurements."""

from run import BUILD, ROOT, TARGETS, comparison_table, output_dir, read_json


def main():
    robotics = BUILD / "robotics"
    metrics = read_json(ROOT / "model/robotics/metrics.json")
    toggles = read_json(robotics / "toggles.json")
    entries = []
    for target, device in TARGETS.items():
        for name, variant in (("Baseline", "baseline"), ("Optimized v1", "v1"), ("Optimized v2", "v2")):
            stats = read_json(robotics / "results" / target / variant / "summary.json")
            stats["jitter_ns"] = 0 if stats["status"] == "routed" else None
            if variant == "v2":
                stats["toggle_reduction"] = toggles["reduction_percent"]
            entries.append((f"{device} {name}", stats))
    seeded = [
        (f"{device} {name}", read_json(output_dir(target, variant) / "summary.json"))
        for target, device in TARGETS.items()
        for name, variant in (("Baseline", "baseline"), ("Optimized v1", "opt"))
        if (output_dir(target, variant) / "summary.json").is_file()
    ]
    report = (
        "# M2S inference benchmark\n\n"
        "## Trained CartPole-v1 policy\n\n"
        f"Mean held-out return {metrics['mean_return']:.1f}/500 across "
        f"{len(metrics['episode_returns'])} standard episodes. The 200-frame replay uses the "
        f"policy's {metrics['trajectory_hz']} Hz closed-loop trajectory from seed "
        f"{metrics['trajectory_seed']}.\n\n"
        + comparison_table(entries)
        + f"\n\nIdentical II=2 replay windows recorded {toggles['ungated_transitions']:,} "
        f"ungated VCD bit transitions and {toggles['gated_transitions']:,} gated transitions. "
        "The counter includes the clock and counts each aliased identifier once.\n\n"
        "Latency and jitter cover accepted inputs at a fixed clock. Peak throughput uses "
        "post-route Fmax divided by initiation interval. Gowin includes the six-pin "
        "routing harness. Block RAM means BSRAM on Gowin and DP16KD on ECP5.\n"
    )
    if seeded:
        report += "\n## Seeded-weight fixture\n\n" + comparison_table(seeded) + "\n"
    frozen = BUILD / "frozen-v2/gowin/summary.json"
    if frozen.is_file():
        report += ("\n## Two-plane seeded-weight check\n\n"
                   "The original dense fixture uses the same two-plane compiler with delta "
                   "gating disabled.\n\n"
                   + comparison_table([("Gowin GW2A-18 two-plane", read_json(frozen))]) + "\n")
    output = BUILD / "comparison/benchmark.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
