#!/usr/bin/env python3
"""Build the result figures of the final report from the committed episode logs.

Run from the repository root:
    python3 malmo/docs/world_model/final_report/make_figures.py

Every input is a `*_episodes.csv` under malmo/docs/world_model/results/.
Outputs go to malmo/docs/world_model/final_report/figures/.
"""

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.normpath(os.path.join(HERE, "..", "results"))
OUT = os.path.join(HERE, "figures")

# Matched to the IEEE two-column text block: 3.4 in wide single column.
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.4,
    "lines.linewidth": 1.3,
    "figure.dpi": 150,
})

C_OURS = "#b5273a"      # our world-model agent
C_PPO = "#2b5fa8"       # model-free baseline
C_V1 = "#7a7a7a"        # original DreamerV1
C_ABL = "#c98a00"       # arm B ablation

# run tag -> list of episode logs, one per seed
RUNS = {
    "ours_warm": [
        "m2_demo_warmstart/round3/training/"
        "hunting_vision_dreamer_video_20k_m6warm_20261104_041515_episodes.csv",
        "m2_demo_warmstart/round3/training/"
        "hunting_vision_dreamer_video_20k_m6warm_s2_20261104_210038_episodes.csv",
    ],
    "ppo_warm": [
        "m2_demo_warmstart/training/ppo_warm20k_episodes.csv",
        "m4_original_dreamer/seed2/"
        "hunting_vision_ppo_vision_20k_m3warm_s2_20261129_040445_episodes.csv",
    ],
    "v1_warm": [
        "m4_original_dreamer/training/"
        "hunting_vision_dreamer_v1_20k_v1awarm_20261111_141224_episodes.csv",
        "m4_original_dreamer/training/"
        "hunting_vision_dreamer_v1_20k_v1bwarm_20261111_182800_episodes.csv",
    ],
    "abl_warm": [
        "m4_original_dreamer/training/"
        "hunting_vision_dreamer_video_20k_ablBwarm_20261111_225122_episodes.csv",
    ],
    "ours_bench": [
        "m2_demo_warmstart/round3/training/"
        "hunting_vision_dreamer_video_50k_m6bench_20261104_055639_episodes.csv",
        "m4_original_dreamer/seed2/"
        "hunting_vision_dreamer_video_50k_m6bench_s2r_20261129_040446_episodes.csv",
    ],
    "ppo_bench": [
        "m2_demo_warmstart/training/ppo_bench50k_episodes.csv",
        "m4_original_dreamer/seed2/"
        "hunting_vision_ppo_vision_50k_m3bench_s2_20261129_052155_episodes.csv",
    ],
    "v1_bench": [
        "m4_original_dreamer/training/"
        "hunting_vision_dreamer_v1_50k_v1abench_20261111_151755_episodes.csv",
        "m4_original_dreamer/training/"
        "hunting_vision_dreamer_v1_50k_v1bbench_20261111_193343_episodes.csv",
    ],
    "abl_bench": [
        "m4_original_dreamer/training/"
        "hunting_vision_dreamer_video_50k_ablBbench_20261112_004455_episodes.csv",
    ],
}


def load(rel):
    """Return reward, kill count, kill flag and cumulative steps per episode.

    The warm-up arena holds one cow, so kills and kill episodes agree there.
    A benchmark episode holds three, so the two differ and the paper reports
    kills for the benchmark and kill episodes for the warm-up.
    """
    rows = list(csv.DictReader(open(os.path.join(RESULTS, rel))))
    reward = np.array([float(r["reward"]) for r in rows])
    kills = np.array([int(float(r["kills"])) for r in rows])
    steps = np.array([int(r["steps"]) for r in rows])
    return reward, kills, (kills > 0).astype(float), np.cumsum(steps)


def seeds(tag):
    return [load(p) for p in RUNS[tag]]


def rolling(x, w):
    """Trailing mean over the last w entries.

    Undefined until a full window exists, so that the first episode of a run
    does not set the scale of the whole plot.
    """
    out = np.full(len(x), np.nan)
    for i in range(w - 1, len(x)):
        out[i] = x[i - w + 1:i + 1].mean()
    return out


def band(ax, tag, field, window, color, label, style="-"):
    """Plot the per-seed rolling mean against episode index, as mean and range."""
    curves = []
    for reward, _, killed, _ in seeds(tag):
        series = killed if field == "kill" else reward
        curves.append(rolling(series, window))
    n = min(len(c) for c in curves)
    stack = np.array([c[:n] for c in curves])
    x = np.arange(1, n + 1)
    mean = stack.mean(axis=0)
    ax.plot(x, mean, style, color=color, label=label, zorder=3)
    if len(stack) > 1:
        ax.fill_between(x, stack.min(axis=0), stack.max(axis=0),
                        color=color, alpha=0.15, lw=0, zorder=2)
    return np.nanmax(np.abs(mean))


def fig_warmup():
    fig, ax = plt.subplots(figsize=(3.4, 2.25), constrained_layout=True)
    band(ax, "ours_warm", "kill", 10, C_OURS, "Ours (world model)")
    band(ax, "ppo_warm", "kill", 10, C_PPO, "PPO")
    band(ax, "v1_warm", "kill", 10, C_V1, "DreamerV1 (original)")
    band(ax, "abl_warm", "kill", 10, C_ABL, "Arm B (ours, changes off)", style="--")
    ax.set_xlabel("Warm-up episode")
    ax.set_ylabel("Kill episodes (last 10)")
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlim(10, 150)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v * 100:.0f}%")
    ax.legend(loc="upper left", handlelength=1.6, frameon=True, framealpha=0.92,
              edgecolor="none")
    fig.savefig(os.path.join(OUT, "warmup_kill_rate.pdf"))
    plt.close(fig)


def fig_bench_reward():
    fig, ax = plt.subplots(figsize=(3.4, 2.25), constrained_layout=True)
    band(ax, "ours_bench", "reward", 15, C_OURS, "Ours (world model)")
    band(ax, "ppo_bench", "reward", 15, C_PPO, "PPO")
    band(ax, "v1_bench", "reward", 15, C_V1, "DreamerV1 (original)")
    band(ax, "abl_bench", "reward", 15, C_ABL, "Arm B (ours, changes off)", style="--")
    ax.axhline(0, color="k", lw=0.5, alpha=0.5, zorder=1)
    ax.set_xlabel("Benchmark episode")
    ax.set_ylabel("Reward per episode (last 15)")
    ax.set_xlim(15, 60)
    ax.set_ylim(-80, 80)
    ax.legend(loc="lower left", handlelength=1.6, ncol=2, columnspacing=1.0,
              frameon=True, framealpha=0.92, edgecolor="none")
    fig.savefig(os.path.join(OUT, "bench_reward.pdf"))
    plt.close(fig)


def fig_bench_kills():
    fig, ax = plt.subplots(figsize=(3.4, 2.25), constrained_layout=True)
    for tag, color, label, style in [
        ("ours_bench", C_OURS, "Ours (world model)", "-"),
        ("ppo_bench", C_PPO, "PPO", "-"),
        ("v1_bench", C_V1, "DreamerV1 (original)", "-"),
        ("abl_bench", C_ABL, "Arm B (ours, changes off)", "--"),
    ]:
        for i, (_, kills, _, cum) in enumerate(seeds(tag)):
            ax.step(cum / 1000.0, np.cumsum(kills), style, color=color,
                    where="post", alpha=1.0 if i == 0 else 0.55,
                    label=label if i == 0 else None)
    ax.set_xlabel("Environment steps (thousands)")
    ax.set_ylabel("Cumulative kills")
    ax.set_xlim(0, 52)
    ax.legend(loc="upper left", handlelength=1.6, frameon=True, framealpha=0.92,
              edgecolor="none")
    fig.savefig(os.path.join(OUT, "bench_kills.pdf"))
    plt.close(fig)


def summary():
    """Print the numbers quoted in the paper, so the text can be checked."""
    print(f"{'run':<12} {'eps':>5} {'kills':>6} {'killeps':>8} {'rate':>7} "
          f"{'last30 R':>9} {'thirds':>22} {'pits':>5}")
    for tag in RUNS:
        for path in RUNS[tag]:
            rows = list(csv.DictReader(open(os.path.join(RESULTS, path))))
            kills = sum(int(float(r["kills"])) for r in rows)
            keps = sum(1 for r in rows if int(float(r["kills"])) > 0)
            pits = sum(1 for r in rows if r["outcome"] == "stuck_in_pit")
            rew = np.array([float(r["reward"]) for r in rows])
            t = np.array_split(rew, 3)
            thirds = " / ".join(f"{p.mean():+.0f}" for p in t)
            print(f"{tag:<12} {len(rows):>5} {kills:>6} {keps:>8} "
                  f"{keps/len(rows):>6.1%} {rew[-30:].mean():>9.1f} "
                  f"{thirds:>22} {pits:>5}")




# ── Policy probe: what the actor does with what the latent knows ─────────────
# Produced by evaluation/policy_probe.py on held-out biome demonstrations.
# Hard-coded because each row is one offline probe run, not a log file.
PROBE = [
    # label,                  turn-toward, approach, attack-in-range
    ("PPO\n(seed 2)",               0.541, 0.002, 0.526),
    ("Ours r3\n(best)",             0.588, 0.032, 0.111),
    ("Ours r3\n(seed 2)",           0.619, 0.118, 0.289),
    ("Ours r4\n(m10)",              0.636, 0.217, 0.095),
    ("Guided\n(ours)",              0.935, 0.772, 0.714),
]
TEACHER = (0.962, 0.758, 0.779)


def fig_probe():
    labels = [p[0] for p in PROBE]
    series = [("Turn toward prey", 1, "#6b7f9e"),
              ("Approach when ahead", 2, C_OURS),
              ("Attack when in range", 3, "#2e8b74")]
    x = np.arange(len(PROBE))
    width = 0.25
    fig, ax = plt.subplots(figsize=(3.4, 2.5), constrained_layout=True)
    plt.setp(ax.get_xticklabels(), fontsize=6.2)
    for i, (name, idx, color) in enumerate(series):
        vals = [p[idx] for p in PROBE]
        ax.bar(x + (i - 1) * width, vals, width, label=name, color=color,
               edgecolor="none")
        ax.axhline(TEACHER[idx - 1], color=color, lw=0.8, ls=":", alpha=0.85,
                   zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Rate on held-out steps")
    ax.set_ylim(0, 1.18)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v * 100:.0f}%")
    from matplotlib.lines import Line2D
    handles, names = ax.get_legend_handles_labels()
    handles.append(Line2D([0], [0], color="#555", lw=0.9, ls=":"))
    names.append("Scripted teacher")
    ax.legend(handles, names, loc="upper left", frameon=True, framealpha=0.95,
              edgecolor="none", handlelength=1.4, fontsize=6.2, ncol=2,
              columnspacing=0.9)
    fig.savefig(os.path.join(OUT, "policy_probe.pdf"))
    plt.close(fig)




# ── Locomotion against pit deaths: the benchmark rewards standing still ─────
# From locomotion_vs_pits.py (per-step action logs + episode outcomes).
LOCO = [
    # label,                 move%, pits per 100 ep, kills, is_guided
    ("Ours r3 s0",            0.091,  8.3, 14, False),
    ("Ours r3 s2",            0.160, 20.3,  8, False),
    ("PPO s0",                0.334, 16.7, 12, False),
    ("PPO s2",                0.212, 23.1,  6, False),
    ("Ours r4 m10",           0.541, 27.4,  6, False),
    ("Ours r4 m11",           0.262, 21.0,  3, False),
    ("A1 guided",             0.310, 23.8,  1, True),
    ("D1 guided",             0.304, 30.0,  0, True),
]


def fig_loco():
    fig, ax = plt.subplots(figsize=(3.4, 2.5), constrained_layout=True)
    for label, mv, pits, kills, guided in LOCO:
        color = C_OURS if guided else C_PPO
        ax.scatter(mv * 100, pits, s=18 + 9 * kills, color=color,
                   alpha=0.85, edgecolor="white", linewidth=0.6, zorder=3)
        ax.annotate(label, (mv * 100, pits), textcoords="offset points",
                    xytext=(5, 4), fontsize=5.6, color="#333")
    xs = np.array([p[1] for p in LOCO]) * 100
    ys = np.array([p[2] for p in LOCO])
    m, b = np.polyfit(xs, ys, 1)
    gx = np.linspace(xs.min() - 2, xs.max() + 4, 20)
    ax.plot(gx, m * gx + b, "--", color="#888", lw=0.9, zorder=1)
    ax.set_xlabel("Actions that move the agent (%)")
    ax.set_ylabel("Pit deaths per 100 episodes")
    ax.set_xlim(2, 62)
    ax.text(0.98, 0.04, "marker size $\\propto$ kills", transform=ax.transAxes,
            ha="right", fontsize=6, color="#555")
    fig.savefig(os.path.join(OUT, "loco_vs_pits.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_warmup()
    fig_bench_reward()
    fig_bench_kills()
    fig_probe()
    fig_loco()
    summary()
    print("figures written to", OUT)
