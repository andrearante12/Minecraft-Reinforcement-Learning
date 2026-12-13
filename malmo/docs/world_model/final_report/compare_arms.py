#!/usr/bin/env python3
"""Compile every benchmark arm into one table.

    python3 malmo/docs/world_model/final_report/compare_arms.py

Reward is NOT comparable across arms: the guided arms add per-step proximity,
facing and in-range terms, which inflate the episode return without the agent
doing anything more. Kills, kill episodes, pit deaths and steps-per-kill are
the comparable columns, so those are what this prints.
"""

import csv
import glob
import os
import sys

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "..", "..", "..", ".."))
RESULTS = os.path.join(REPO, "malmo", "docs", "world_model", "results")
LOGS = os.path.join(REPO, "malmo", "rl", "logs")

# label -> (glob pattern, "results" or "logs")
ARMS = [
    ("ours r3 (m6bench) s0", "m2_demo_warmstart/round3/training/*m6bench_2026*_episodes.csv", "r"),
    ("ours r3 (m6bench) s2", "m4_original_dreamer/seed2/*m6bench_s2r*_episodes.csv", "r"),
    ("ours r4 (m10bench)", "m3_world_model/training/*m10bench*_episodes.csv", "r"),
    ("ours r4 (m11bench)", "m3_world_model/training/*m11bench*_episodes.csv", "r"),
    ("PPO s0", "m2_demo_warmstart/training/ppo_bench50k_episodes.csv", "r"),
    ("PPO s2", "m4_original_dreamer/seed2/*m3bench_s2*_episodes.csv", "r"),
    ("DreamerV1 s0", "m4_original_dreamer/training/*v1abench*_episodes.csv", "r"),
    ("DreamerV1 s1", "m4_original_dreamer/training/*v1bbench*_episodes.csv", "r"),
    ("arm B", "m4_original_dreamer/training/*ablBbench*_episodes.csv", "r"),
    ("A1 guided (bench)", "*A1bench*_episodes.csv", "l"),
    ("B1 guided+risk (bench)", "*B1bench*_episodes.csv", "l"),
    ("D1 max-guidance (bench)", "*D1bench*_episodes.csv", "l"),
    ("A1 guided (warm, biomes)", "*A1warm*_episodes.csv", "l"),
    ("B1 guided+risk (warm, biomes)", "*B1warm*_episodes.csv", "l"),
    ("D1 max-guidance (warm, biomes)", "*D1warm*_episodes.csv", "l"),
    ("E1 auto-attack OFF (warm)", "*E1noauto*_episodes.csv", "l"),
]


def rows_for(pattern, where):
    base = RESULTS if where == "r" else LOGS
    hits = sorted(glob.glob(os.path.join(base, pattern)))
    if not hits:
        return None
    return list(csv.DictReader(open(hits[-1])))


def main():
    print(f"{'arm':31} {'eps':>4} {'steps':>7} {'kills':>6} {'killeps':>8} "
          f"{'steps/kill':>11} {'pits':>5} {'lava':>5} {'TO':>4}")
    print("-" * 92)
    for label, pattern, where in ARMS:
        rows = rows_for(pattern, where)
        if not rows:
            print(f"{label:31} {'(no log yet)':>20}")
            continue
        kills = sum(int(float(x["kills"])) for x in rows)
        keps = sum(1 for x in rows if int(float(x["kills"])) > 0)
        steps = sum(int(x["steps"]) for x in rows)
        pits = sum(1 for x in rows if x["outcome"] == "stuck_in_pit")
        lava = sum(1 for x in rows if x["outcome"] == "lava")
        to = sum(1 for x in rows if x["outcome"] == "timeout")
        spk = f"{steps / kills:,.0f}" if kills else "-"
        print(f"{label:31} {len(rows):4} {steps:7,} {kills:6} {keps:8} "
              f"{spk:>11} {pits:5} {lava:5} {to:4}")
    print()
    print("steps/kill is the headline: lower is better, and it is the only")
    print("column that is fair across arms with different reward functions")
    print("and different episode counts.")


if __name__ == "__main__":
    sys.exit(main())
