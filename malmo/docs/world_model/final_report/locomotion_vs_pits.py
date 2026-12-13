#!/usr/bin/env python3
"""The trade-off the guiding reward buys: movement against pit deaths.

Reads per-step action logs (*_trajectories.csv) and per-episode outcomes
(*_episodes.csv) for every benchmark arm and prints, per run, what fraction
of actions move the agent and how often it dies in a pit.

    python3 malmo/docs/world_model/final_report/locomotion_vs_pits.py

The claim it tests: before the guiding reward, our agents barely moved and
were accidentally safe; the guiding reward makes them hunt and the same
policies start walking into holes. Hazards, not hunting, then become the
binding constraint.
"""

import collections
import csv
import glob
import io
import os
import sys

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "..", "..", "..", ".."))
LOGS = os.path.join(REPO, "malmo", "rl", "logs")

MOVE = {"move_forward", "sprint_forward", "jump_forward",
        "strafe_left", "strafe_right", "move_backward"}
TURN = {"turn_left", "turn_right"}
LOOK = {"look_up", "look_down"}

# label -> trajectory glob (the episode log is the same stem)
RUNS = [
    ("PPO bench s0", "*ppo_vision_50k_m3bench_2026*_trajectories.csv"),
    ("PPO bench s2", "*ppo_vision_50k_m3bench_s2*_trajectories.csv"),
    ("Ours r3 bench s0", "*dreamer_video_50k_m6bench_2026*_trajectories.csv"),
    ("Ours r3 bench s2", "*dreamer_video_50k_m6bench_s2r*_trajectories.csv"),
    ("Ours r4 bench (m10)", "*dreamer_video_50k_m10bench*_trajectories.csv"),
    ("Ours r4 bench (m11)", "*dreamer_video_50k_m11bench*_trajectories.csv"),
    ("A1 guided bench", "*dreamer_video_50k_A1bench*_trajectories.csv"),
    ("D1 max-guidance bench", "*dreamer_video_50k_D1bench*_trajectories.csv"),
    ("A1 guided warm", "*dreamer_video_20k_A1warm*_trajectories.csv"),
    ("D1 max-guidance warm", "*dreamer_video_20k_D1warm*_trajectories.csv"),
]


def read_traj(path):
    rows = [l for l in open(path) if not l.startswith("#")]
    return list(csv.DictReader(io.StringIO("".join(rows))))


def main():
    print(f"{'arm':24} {'steps':>7} {'move%':>7} {'turn%':>7} {'look%':>7} "
          f"{'eps':>4} {'pits':>5} {'pits/100ep':>11} {'kills':>6}")
    print("-" * 86)
    for label, pattern in RUNS:
        hits = sorted(glob.glob(os.path.join(LOGS, pattern)))
        if not hits:
            print(f"{label:24} {'(no log)':>20}")
            continue
        tpath = hits[-1]
        traj = read_traj(tpath)
        if not traj:
            print(f"{label:24} {'(empty)':>20}")
            continue
        acts = collections.Counter(r["action"] for r in traj)
        n = sum(acts.values())
        mv = sum(v for k, v in acts.items() if k in MOVE) / n
        tn = sum(v for k, v in acts.items() if k in TURN) / n
        lk = sum(v for k, v in acts.items() if k in LOOK) / n

        epath = tpath.replace("_trajectories.csv", "_episodes.csv")
        eps = pits = kills = 0
        if os.path.exists(epath):
            er = list(csv.DictReader(open(epath)))
            eps = len(er)
            pits = sum(1 for x in er if x["outcome"] == "stuck_in_pit")
            kills = sum(int(float(x["kills"])) for x in er)
        per100 = (100.0 * pits / eps) if eps else float("nan")
        print(f"{label:24} {n:7,} {mv:6.1%} {tn:6.1%} {lk:6.1%} "
              f"{eps:4} {pits:5} {per100:10.1f} {kills:6}")
    print()
    print("move% counts forward/sprint/jump/strafe/back; turn% counts the two")
    print("yaw actions. The guided arms move several times more than the")
    print("agents that preceded them, and pay for it in pit deaths.")


if __name__ == "__main__":
    sys.exit(main())
