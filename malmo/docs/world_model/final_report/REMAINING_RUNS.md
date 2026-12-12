# Remaining runs for the final report

Status on 2026-12-12. Everything offline is done. Only live Malmo work is
left, and it is optional: the paper is complete and honest without it.

## 1. What is already verified (no workstation needed)

| Check | Command | Result |
|---|---|---|
| DreamerV1 baseline, offline | `conda run -n train_env python malmo/rl/tests/smoke_dreamer_v1.py` | PASS |
| Vision Dreamer + planner, offline | `conda run -n train_env python malmo/rl/tests/smoke_dreamer_vision.py` | PASS |
| Byte-compile of every changed file | `python3 -m py_compile ...` | PASS |
| Seed-2 checkpoints load | offline load check (see §4) | PASS, with one caveat |
| Paper builds, no overfull boxes | `latexmk -pdf main.tex` | PASS, 9 pages |
| Figures match the logs | `python3 make_figures.py` | PASS |

## 2. What is left

Two cells of Table IV are marked "not run": greedy evaluation of the
**seed-2** checkpoints. Seed-0 evaluations exist for every arm, so this
fills a gap rather than fixing an error.

Six cells in total: 2 checkpoints x 3 worlds x 10 episodes.

| Arm | Checkpoint |
|---|---|
| Ours, seed 2 | `dreamer_video_hunting_vision_dreamer_video_50k_m6bench_s2r_ep206_final.pt` |
| PPO, seed 2 | `ppo_vision_hunting_vision_ppo_vision_50k_m3bench_s2_ep229_final.pt` |

Worlds: training mix (default), plains, held-out forest.

## 3. Cost

One cell is about 8,000 environment steps, from the seed-0 evaluation logs.
At about 0.2 s per step plus world resets, one cell takes **30 to 40
minutes**.

| Plan | Minecraft clients | Wall clock |
|---|---|---|
| Sequential | 1 | about 3.5 h |
| Three streams, one per world | 3 | about 75 min |

Three streams fit the hardware, but not with much room. A Dreamer
evaluation holds about 1.7 GB of GPU memory and each Minecraft client holds
about 0.5 GB, so three streams peak near 6.6 GB of the 8 GB on the RTX 4070.
Close every other GPU application first. If memory runs out, drop to two
streams and accept about 2 hours.

## 4. The one trap, already found

The PPO seed-2 checkpoint was trained with `--cfg VWM_PRIV_AUX=False`. Its
evaluation **must** pass the same flag. Without it the load fails:

```
RuntimeError: Error(s) in loading state_dict for VisionActorCritic:
Missing key(s) in state_dict: "priv_head.0.weight", ...
```

Our Dreamer checkpoint loads with no overrides. Both were confirmed offline
before writing this plan, so no Minecraft time is at risk.

`--fair` is a no-op at evaluation time: `apply_fair_settings` only changes
demonstration and behaviour-cloning coefficients, which evaluation does not
read. Leave it off.

## 5. Runbook

Run the three streams at the same time. Each stream owns one world, one
Minecraft port and one env-server port.

| Stream | World | Malmo port | Env-server port | `MALMO_WORLD_SEEDS` |
|---|---|---|---|---|
| A | training mix | 10010 | 9990 | unset (meadow, plains, tundra, desert) |
| B | plains | 10011 | 9991 | `plains` |
| C | forest (held out) | 10012 | 9992 | `forest` |

### Step 1 — start three Minecraft clients

Open three terminals. Run one line in each.

```bash
cd /home/andre/Minecraft-Reinforcement-Learning/malmo/Minecraft && ./launchClient.sh -port 10010
```

Repeat with `-port 10011` and `-port 10012`. Wait until each window shows
the main menu.

### Step 2 — start three env servers (conda: malmo)

```bash
cd /home/andre/Minecraft-Reinforcement-Learning && MALMO_HUNT_LEVEL=1 conda run -n malmo python malmo/rl/envs/env_server.py --env hunting_vision --port 9990 --malmo-port 10010
```

```bash
cd /home/andre/Minecraft-Reinforcement-Learning && MALMO_HUNT_LEVEL=1 MALMO_WORLD_SEEDS=plains conda run -n malmo python malmo/rl/envs/env_server.py --env hunting_vision --port 9991 --malmo-port 10011
```

```bash
cd /home/andre/Minecraft-Reinforcement-Learning && MALMO_HUNT_LEVEL=1 MALMO_WORLD_SEEDS=forest conda run -n malmo python malmo/rl/envs/env_server.py --env hunting_vision --port 9992 --malmo-port 10012
```

`MALMO_HUNT_LEVEL=1` is the config default. It is written out so that the
world is never in doubt.

### Step 3 — evaluate our agent, three cells at once (conda: train_env)

```bash
cd /home/andre/Minecraft-Reinforcement-Learning && mkdir -p malmo/docs/world_model/results/m4_original_dreamer/seed2/eval/ours && conda run -n train_env python malmo/rl/evaluation/evaluate_hunting.py --algo dreamer_video --checkpoint malmo/rl/checkpoints/dreamer_video_hunting_vision_dreamer_video_50k_m6bench_s2r_ep206_final.pt --episodes 10 --port 9990 --csv malmo/docs/world_model/results/m4_original_dreamer/seed2/eval/ours/greedy_trainmix.csv
```

Repeat with `--port 9991 --csv .../ours/greedy_plains.csv` and
`--port 9992 --csv .../ours/greedy_forest.csv`.

### Step 4 — evaluate PPO, three cells at once

Note the required `--cfg VWM_PRIV_AUX=False`.

```bash
cd /home/andre/Minecraft-Reinforcement-Learning && mkdir -p malmo/docs/world_model/results/m4_original_dreamer/seed2/eval/ppo && conda run -n train_env python malmo/rl/evaluation/evaluate_hunting.py --algo ppo_vision --cfg VWM_PRIV_AUX=False --checkpoint malmo/rl/checkpoints/ppo_vision_hunting_vision_ppo_vision_50k_m3bench_s2_ep229_final.pt --episodes 10 --port 9990 --csv malmo/docs/world_model/results/m4_original_dreamer/seed2/eval/ppo/greedy_trainmix.csv
```

Repeat with `--port 9991 --csv .../ppo/greedy_plains.csv` and
`--port 9992 --csv .../ppo/greedy_forest.csv`.

### Step 5 — shut down

Stop the six Python processes, then close the three Minecraft windows.

## 6. After the runs

1. Read the six CSVs. Each row carries outcome, reward, steps, kills,
   biome and ms per action.
2. Update the comparison table in
   `../results/m4_original_dreamer/README.md` §4. Replace the three
   "not run" cells in the seed-2 columns.
3. Update the `Eval. Kills` column of Table IV in `main.tex`, and the
   sentence in Section IX-C that reports evaluation kills.
4. Update the Table IV caption, which currently records the uneven episode
   counts per cell. With the seed-2 cells filled it can be simplified.
5. Rebuild: `latexmk -pdf main.tex`. The figures do not change, because
   they come from the training logs rather than the evaluation logs.

## 7. If the result is awkward

Evaluation at 10 episodes per cell is noisy, and the seed-0 cells already
show kill counts of 0 to 3. A seed-2 result that disagrees with seed 0 is a
finding about variance, not a problem to hide. The paper's Limitations
section already states that evaluation cells are 10 episodes, so either
outcome fits the argument as written.

## 8. Optional, only if there is a free night

Neither of these changes a claim in the paper. Both would strengthen one.

- **A third seed of the benchmark for ours and PPO.** The benchmark margin
  (22 kills against 18) is the paper's weakest quantitative claim, and
  run-to-run variance is large. A third seed per arm is about 8 hours.
- **A simultaneous PPO benchmark re-run on current code.** The Limitations
  section notes that PPO's first benchmark seed predates some shared-code
  fixes. All were protocol-neutral, but a re-run would remove the caveat.
  About 4 hours.
