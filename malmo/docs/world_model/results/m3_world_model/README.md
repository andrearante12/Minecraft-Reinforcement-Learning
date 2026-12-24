# Round 4 (2026-11-08): improving the world model itself

Scope for this round, by request: the world model only. No PPO re-runs, no
protocol changes. Everything here is measured offline first with
`malmo/rl/evaluation/wm_scorecard.py` (no Malmo in the loop, ~4 min per
variant), then the winning configuration gets one live run.

Starting point: the round-3 best checkpoint
`dreamer_video_hunting_vision_dreamer_video_10k_m8haz_ep202_final.pt` and the
round-3 configuration (`hunting_vision_cfg.py` defaults).

## 1. The scorecard

`wm_scorecard.py` loads several demo directories, each with a tag, holds out
the last 25% of episodes per tag, trains (or loads) a world model and scores
it from **open-loop dreams** of k = 1, 4, 8, 15 steps (prior rollouts with the
real actions, no frames) started from every 4th posterior of each held-out
episode:

| column | meaning |
|---|---|
| bear / dist / inrng | ridge R² from the dreamed state at t+k to the true cow bearing (sin, cos), normalised distance and in-range flag; the ridge is fit on the training split's dreamed states at the same k |
| tk/cp | token error of the dream at t+k divided by the error of copying the tokens at t (below 1: the dream beats "nothing moves") |
| tk/po | the same divided by the posterior's own reconstruction error at t+k (the floor) |
| r_cor, gap | correlation and mean difference of the predicted vs real reward for the action taken at t+k |
| kill% | kill recall: real reward ≥ 50 and the dream predicts ≥ 10 |
| R_cor | correlation of the k-step predicted vs real return along the dream |
| AUCk / AUCh | AUC of the predicted end-of-episode probability vs the real terminal step, on kill-ending and hazard-ending episodes |

Also printed: the posterior (k = 0) readout, and the predicted reward after each
of the 12 actions with the cow in vs out of range (counterfactual).

**Calibration.** A ridge from the *true* cow state at t plus the next k actions
reaches bearing R² 0.92 / 0.49 / 0.18 / 0.06 at k = 1 / 4 / 8 / 15 on the flat
arena teacher data (0.84 / 0.33 / 0.15 / 0.14 on the biomes). The teacher
always turns toward the cow, so the future bearing has little variance on
teacher data; long-horizon judgement rests on distance, in-range, kill recall,
reward correlation and the hazard AUC. Distance is predictable (0.96 / 0.69 /
0.44 / 0.22 flat, 0.98 / 0.89 / 0.79 / 0.63 biomes).

### Round-3 checkpoint on flat-arena + hazard held-out episodes (both in its training data)

| k | bear | dist | inrng | tk/cp | tk/po | r_cor | gap | kill% | R_cor | AUCk | AUCh |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.69 | 0.64 | 0.59 | 0.82 | 1.21 | 0.70 | −0.85 | 60 | 0.98 | 0.98 | 0.97 |
| 4 | 0.63 | 0.66 | 0.10 | 0.49 | 1.56 | 0.41 | −0.46 | 25 | 0.50 | 0.91 | 0.86 |
| 8 | 0.49 | 0.56 | 0.05 | 0.47 | 1.90 | 0.07 | −0.68 | 0 | 0.70 | 0.70 | 0.88 |

Posterior readout: bearing 0.76, dist 0.71, in_range 0.78. Reading: the
posterior knows the cow; the dream keeps the bearing for a few steps but loses
*in range* almost at once (0.59 → 0.10 → 0.05) and with it the kill (recall 60%
at one step, 0 at eight). Hazard endings are predicted well at every horizon.
On the flat arena the counterfactual reward head still prefers `back`,
`strafe` and `noop` over `fwd` with the cow in range (actions the teacher never
takes), which is the planner's failure mode seen in round 3.

## 2. New data (recorded tonight, `/tmp/claude-1000/mc/demos/`, not in git)

The model had only ever seen teacher-distribution actions, 36 hazard walks and
no biome episodes recorded under the current rewards. `generate_hunting_demos.py`
gained `--epsilon P` (teacher with P random actions), `--random` (random policy
with 1–6 step action persistence), `--seed`, and now stores the hazard offset
(`hazard` array) and the world seed per episode.

| set | world | policy | episodes |
|---|---|---|---|
| L1_noisy | four training biomes | teacher, ε = 0.3 | 25 |
| L1_random | four training biomes | random, ≤ 400 steps | 20 |
| L1_hazard2 | four training biomes | hazard walks | 30 |
| L1_teacher | four training biomes | teacher | 15 |
| L0_noisy | flat arena | teacher, ε = 0.3 | 20 |
| L0_random | flat arena | random, ≤ 200 steps | 10 |
| forest_probe | forest (held out) | teacher | 10, scoring only |

## 3. Model knobs added (`models/video_world_model.py`, all off by default)

- `VWM_OVERSHOOT_K` / `VWM_OVERSHOOT_SCALE` / `VWM_OVERSHOOT_PRIV`: latent
  overshooting (open-loop priors 2..K steps ahead trained to the detached
  posterior, free-nats clamped) with the privileged aux head also reading the
  dreamed states.
- `VWM_TOKEN_WEIGHT="var"`: token-reconstruction loss weighted per element by
  its temporal variance in the window (what changes in the camera counts).
- `VWM_KILL_WEIGHT`: reward-loss weight of |r| ≥ 20 steps.
- `VWM_REWARD_TWOHOT` (+ `VWM_REWARD_BINS`): two-hot symlog categorical
  reward heads (DreamerV3 style), ensemble-compatible.
- `HAZARD_DEMO_OUTCOMES=None` (`algos/dreamer_video.py`): the hazard buffer can
  hold a whole exploration set (noisy teacher, random, hazard walks) that is
  used for world-model batches only and never behaviour-cloned.
- `models/frozen_encoder.py`: falls back to the cached DINOv2 repo when GitHub
  is unreachable (it returned 504s tonight).

## 4. Results

### Pass 1 (04:06–04:40): nine single changes, 3,000 pretraining steps, old data only

Data: flat arena (60 eps), October biome set (50 eps), hazard walks (36 eps);
last 25% of each held out. Pooled held-out numbers, k = 1 / 8:

| variant | bear | dist | inrng | tk/cp | r_cor | kill% | R_cor | AUCh |
|---|---|---|---|---|---|---|---|---|
| base | 0.27 / 0.17 | 0.47 / 0.39 | 0.50 / 0.49 | 1.51 / 0.84 | 0.26 / 0.24 | 9 / 0 | 0.51 / 0.32 | 0.96 / 0.82 |
| overshoot K=4 | 0.27 / 0.17 | 0.41 / 0.44 | 0.45 / 0.49 | 1.51 / 0.81 | 0.28 / 0.38 | 18 / 25 | 0.43 / 0.28 | 0.95 / 0.79 |
| overshoot K=8 | 0.32 / 0.22 | 0.46 / 0.41 | 0.46 / 0.50 | 1.53 / 0.80 | 0.34 / 0.32 | 18 / 25 | 0.57 / 0.32 | 0.92 / 0.65 |
| token var-weight | 0.28 / 0.20 | 0.43 / 0.42 | 0.49 / 0.49 | 1.53 / 0.90 | 0.30 / 0.43 | 18 / 25 | 0.54 / 0.34 | 0.98 / 0.80 |
| two-hot reward | 0.24 / 0.23 | 0.49 / 0.48 | 0.48 / 0.50 | 1.50 / 0.83 | 0.40 / 0.21 | 27 / 0 | 0.58 / 0.33 | 0.89 / 0.68 |
| kill weight 5 | 0.27 / 0.15 | 0.48 / 0.38 | 0.50 / 0.47 | 1.51 / 0.84 | 0.28 / 0.10 | 9 / 0 | 0.57 / 0.25 | 0.96 / 0.79 |
| window 64 | 0.31 / 0.14 | 0.49 / 0.50 | 0.42 / 0.47 | 1.45 / 0.83 | 0.31 / 0.21 | 27 / 12 | 0.48 / 0.25 | 0.92 / 0.92 |
| deter 512 | 0.27 / 0.16 | 0.49 / 0.47 | 0.43 / 0.42 | 1.47 / 0.85 | 0.37 / 0.35 | 27 / 25 | 0.41 / 0.31 | 0.93 / 0.75 |
| **token grid 8×8** | 0.32 / 0.23 | **0.51 / 0.49** | 0.44 / 0.47 | **1.23 / 0.77** | **0.40** / 0.25 | 27 / 12 | **0.65** / 0.33 | 0.93 / 0.86 |

Two baseline seeds at 10,000 steps (pass 2) put the seed noise at about
±0.05 on the R² columns and ±10 points on kill recall, and 10,000 steps were
no better than 3,000 (posterior bearing 0.22 / 0.30 vs 0.28): on this data the
model is limited by data, not by training time. Only the 8×8 token grid (65
tokens instead of 17) stands clear of the noise, on distance, token error and
one-step reward. Nothing in pass 1 helps the dream keep *in range* beyond a
few steps.

Note on the one-step token ratio above 1: the dream's token prediction is worse
than copying the previous frame's tokens at k = 1 (frames change little per
step; the latent's reconstruction is lossy), and only beats copying from k = 4
on. The 8×8 grid narrows this (1.51 → 1.23).

### Pass 3 (05:06–): the same changes on all data, with the new exploration sets

The first attempt exposed two scorer bugs, fixed before the re-run: the readout
ridge was fit on all training tags pooled (negative R² on tags with a different
cow-state distribution) and R² blew up on tags whose target barely varies (the
random policy is almost never in range). Now the ridge is fit per tag and R² is
NaN when the held-out target's std is below 0.05.

**Reference: the round-3 checkpoint on the new held-out data** (`REF_m8haz`,
scored with the fixed scorer). Pooled, k = 1 / 4 / 8: dist 0.19 / 0.17 / 0.15,
in-range 0.54 / 0.54 / 0.54, return corr 0.31 / 0.18 / 0.18, kill recall 6 / 0 /
7 %, token ratio **2.94 / 1.96 / 1.69**. By tag at k = 8: flat arena (its own
training distribution) token ratio 0.40 and kill recall 50 %; forest 3.25;
random-policy biomes 1.58; noisy-teacher biomes 1.44. The 5,000-step offline
baseline trained *with* the exploration sets (`C0_base_s0`) gets 1.90 / 1.30 /
1.16 pooled, forest 2.50, random biomes 1.01, noisy biomes 0.87, return corr
0.53 / 0.34 / 0.31. So the round-3 world model, for all its 80k online steps, is
a specialist of its own trajectories: on actions it did not take, its dream is
worse than "nothing moves". That is the planner's failure mode measured
directly, and the exploration data is the fix for it.

### Pass 3 results (05:06–06:18): all data, 5,000 steps, pooled held-out ("ALL"), k = 1 / 4 / 8

Data: the three old sets plus the six new ones (training split of each), the
forest probe scoring only. JSON per variant in `offline/pass3/`.

| variant | dist | inrng | R_cor | kill% | AUCh | tk/cp |
|---|---|---|---|---|---|---|
| round-3 checkpoint (reference) | 0.19 / 0.17 / 0.15 | 0.54 / 0.54 / 0.54 | 0.31 / 0.18 / 0.18 | 6 / 0 / 7 | 0.86 / 0.65 / 0.59 | 2.94 / 1.96 / 1.69 |
| base, old data only (new tags held out) | −0.03 / −0.05 / −0.03 | 0.49 / 0.47 / 0.45 | 0.43 / 0.27 / 0.27 | 17 / 20 / 33 | 0.81 / 0.75 / 0.76 | 2.31 / 1.58 / 1.38 |
| **base, all data, seed 0** | 0.35 / 0.31 / 0.28 | 0.66 / 0.61 / 0.62 | 0.53 / 0.34 / 0.31 | 11 / 7 / 13 | 0.50 / 0.76 / 0.77 | 1.90 / 1.30 / 1.16 |
| base, all data, seed 1 | 0.30 / 0.26 / 0.24 | 0.62 / 0.61 / 0.59 | 0.49 / 0.30 / 0.29 | 17 / 0 / 0 | 0.75 / 0.78 / 0.76 | 1.92 / 1.35 / 1.19 |
| token grid 8×8, seed 0 | 0.23 / 0.20 / 0.19 | 0.59 / 0.58 / 0.54 | 0.39 / 0.32 / 0.27 | 6 / 0 / 0 | 0.54 / 0.81 / 0.74 | 1.48 / 1.14 / 1.04 |
| token grid 8×8, seed 1 | 0.31 / 0.32 / 0.26 | 0.63 / 0.64 / 0.60 | 0.38 / 0.24 / 0.24 | 6 / 0 / 0 | 0.64 / 0.75 / 0.71 | 1.48 / 1.14 / 1.03 |
| overshoot K=4 | 0.33 / 0.32 / 0.28 | 0.62 / 0.66 / 0.63 | 0.46 / 0.32 / 0.28 | 11 / 0 / 7 | 0.57 / 0.77 / 0.76 | 1.91 / 1.28 / 1.11 |
| KL balance 0.8 | 0.32 / 0.32 / 0.24 | 0.64 / 0.61 / 0.60 | 0.48 / 0.30 / 0.29 | 0 / 0 / 7 | 0.57 / 0.79 / 0.82 | 1.74 / 1.24 / 1.11 |
| overshoot K=4 + KL balance | 0.34 / 0.27 / 0.24 | 0.60 / 0.58 / 0.56 | 0.44 / 0.25 / 0.22 | 0 / 0 / 0 | 0.65 / 0.79 / 0.84 | 1.81 / 1.21 / 1.06 |
| deter 512 | 0.26 / 0.22 / 0.20 | 0.61 / 0.51 / 0.47 | 0.52 / 0.29 / 0.28 | 22 / 7 / 7 | 0.52 / 0.71 / 0.73 | 1.90 / 1.32 / 1.18 |
| two-hot reward | 0.27 / 0.23 / 0.19 | 0.64 / 0.61 / 0.60 | 0.44 / 0.29 / 0.27 | 0 / 0 / 0 | 0.62 / 0.82 / 0.83 | 1.92 / 1.31 / 1.16 |
| token var-weight | 0.32 / 0.24 / 0.22 | 0.65 / 0.62 / 0.61 | 0.51 / 0.34 / 0.31 | 11 / 0 / 13 | 0.54 / 0.80 / 0.79 | 1.86 / 1.34 / 1.22 |
| window 64 | 0.30 / 0.30 / 0.26 | 0.65 / 0.61 / 0.60 | 0.48 / 0.31 / 0.29 | 0 / 0 / 13 | 0.59 / 0.77 / 0.79 | 1.85 / 1.28 / 1.13 |

(The pooled bearing column is omitted: with random-policy tags in the pool the
pooled bearing ridge is meaningless; per-tag bearing is in the JSON.)

Reading, in order of confidence:

1. **Exploration data is the one change that matters.** Same model, same
   steps, scored on the same held-out episodes: training with the noisy-teacher
   / random / hazard sets lifts distance readout from ≈0 to 0.3, in-range from
   0.45 to 0.6, return correlation from 0.43 to 0.53 at one step, and the dream's
   token error relative to copying from 2.31 to 1.90 (k = 1) and 1.38 to 1.16
   (k = 8). It also generalises: on the held-out forest the token ratio goes
   from 2.82 to 2.49, on random-policy biome data from 4.48 to 2.38. The
   round-3 checkpoint, with 80k online steps, is worse than either on
   everything but its own flat-arena trajectories.
2. **Token grid 8×8** reliably improves token prediction (1.48 vs 1.91, both
   seeds) but is slightly worse on return correlation and kill recall, the
   quantities the actor consumes; and the token ratio is not strictly
   comparable across grids (finer tokens change more per step). Not adopted.
3. **Overshooting and KL balancing** nudge dream fidelity (token ratio 1.06–1.11
   at k = 8 vs 1.16–1.19; hazard AUC up to 0.84) without a reward-side gain;
   the combination had the lowest kill recall. Kept as options, not adopted.
4. **Deter 512, two-hot reward, token variance weighting, 64-step windows**:
   within the two-seed noise (±0.05 R², ±10 points kill recall) or worse.

Decision (06:19): the live run `m10` is the round-3 recipe with exactly one
change, the exploration set in 25% of every world-model batch
(`HAZARD_DEMO_PATH=explore`, `HAZARD_DEMO_OUTCOMES=None`,
`HAZARD_WM_FRACTION=0.25`, also during the 3,000-step demo pretraining).
Behaviour cloning and imagination starts still use the 50 flat-arena kill demos
only, so the protocol's inputs, rewards, demos and budgets are unchanged; the
world model just sees what wrong actions and hazards do.

## 5. Live run m10 (06:19–)

Warm-up: flat arena, 20k steps, 3 clients, then the four-biome benchmark for
50k steps from the warm checkpoint, then greedy / veto-planner / argmax-planner
evaluations on the training mix, plains and the held-out forest. The argmax
planner is the acid test: it lost in every round-3 configuration because the
model misjudged actions the actor does not take.

### Warm-up result (06:19–08:00): **116 kills in 150 episodes (77%)**

Kills per 10 episodes: 9 4 5 3 6 7 9 9 9 9 10 8 9 10 9. Second half 82 / 90
(91%). Round 3's two runs of the same recipe without the exploration data:
60% (67% second half) and 67% (66%); PPO 52%. Mean reward 115 over the run,
136 over the last 30 episodes. BC warm start reached 83% teacher match (round 3:
85–86%), so the gain is not from the warm start. Checkpoint
`dreamer_video_hunting_vision_dreamer_video_20k_m10warm_ep151_final.pt`.
Training diagnostics by fifth of the run (`training/*m10warm*updates.csv`):

| | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| bc_match | 0.78 | 0.81 | 0.82 | 0.83 | 0.84 |
| entropy | 0.78 | 0.75 | 0.72 | 0.68 | 0.67 |
| imag_return | 6.97 | 16.14 | 22.37 | 27.30 | 30.74 |
| optimism_gap | −0.36 | −0.30 | −0.59 | −0.75 | −0.83 |
| real_reward_ema | 0.44 | 0.42 | 0.79 | 1.03 | 1.15 |
| vwm_priv | 0.50 | 0.39 | 0.36 | 0.34 | 0.33 |
| vwm_kl | 4.96 | 4.58 | 4.30 | 4.23 | 4.20 |
| critic_loss | 4.51 | 5.96 | 8.82 | 10.85 | 12.65 |

Compared with round 3's warm-up: teacher match stays lower (0.84 vs 0.95 at
the end), entropy higher (0.67 vs 0.42), and the model is *pessimistic* rather
than honest (imagined reward below real by 0.8/step at the end, where round 3
sat at 0.0 to −0.1). The actor is leaning less on the teacher and more on a
world model that under-promises; the real reward per step more than doubled
over the run (0.44 → 1.15). The aux loss is higher (0.33 vs 0.22) because a
quarter of every batch is now hazard walks and random actions, whose cow
targets are harder.

### Benchmark (08:00–): early reading and a new limiting factor

At 18 episodes: 3 kill episodes (round 3 had 3 at the same point), outcomes 9
timeouts, **8 pit deaths**, 1 lava. Round 3's benchmark had 1 pit death in its
first 15 episodes and 5 in 60. The action mix explains it (first 9k benchmark
steps): the round-3 policy spent **79% of its actions on `turn_left`** and 4%
on moving, so it rarely met a pit and rarely hunted (53 of its 60 episodes were
timeouts); the new policy moves 45% of the time (`sprint_forward` 30%,
`move_forward` 15%) and hunts, and walks into pits. Pits are now the limiting
factor, not the hunt.

**Hazard aux target** (`VWM_HAZARD_AUX`, implemented 08:45): the aux head also
regresses the offset to the nearest hazard, labels from `info["hazard_rel"]`
(now stored by the demo generator and the online buffer). Offline, 1,500 steps
on the four biome sets: the hazard loss stays high (0.64 in (blocks/8)² units,
about 3.7 blocks RMSE per axis) and the dream's hazard readout is no better than
without the target (negative R² on every tag for both). The nearest hazard is
usually out of view in a first-person camera, so the target is largely
unobservable; a memory of hazards once seen would need longer training than a
night allows. Implemented but not adopted.

### Benchmark at 64 episodes / 41k steps (11:04): the warm-up gain does not carry over

5 kill episodes (round 3: 12 in 60, 7 by this step count), kills per 10
episodes 1 2 0 2 0 0 0, mean reward −27 (round 3: −13 → +43). Outcomes: 38
timeouts, **18 pit deaths**, 2 lava, 6 mission-ended (round 3: 53 / 5 / 0 / 1).
By biome: tundra 4 / 16 (round 3: 2 / 19), plains 1 / 18, meadow **0 / 17**
(round 3: 6 / 15), desert 0 / 13. Diagnostics by third: teacher match
0.86 → 0.92, entropy 0.61 → 0.50, imagined return 26 → 28 while real reward per
step sits at −0.04, so the **optimism gap is +0.15 → +0.20** (round 3's
benchmark: −0.03 → −0.10; this run's warm-up: −0.8). On the biomes the model
now over-rates its dreams. A plausible mechanism, untested: the exploration set
contains noisy-teacher biome episodes worth +400 (three cows killed), so the
reward head learns that biome trajectories pay, while the actor's own biome
trajectories do not; the actor then trains on optimistic dreams, moves a lot
(45% locomotion vs 4%) and walks into pits (18 vs 5). The one change that made
the flat warm-up 77% made the hard worlds worse.

**Benchmark final (11:35): 6 kills in 73 episodes, 48k steps**, kills per 10
episodes 1 2 0 2 0 0 0 1, mean reward by thirds −26 / −23 / −32. Outcomes 44
timeouts, 20 pit deaths, 2 lava, 7 mission-ended. By biome: tundra 4 / 16,
plains 1 / 23, meadow 1 / 20, desert 0 / 14. Round 3 on the same protocol: 14
kills in 60, −13 → +43, 5 pit deaths. Checkpoint
`..._50k_m10bench_ep225_final.pt`; evaluations (greedy / veto / argmax planner
on the training mix, plains, forest) in `eval/m10/`.

**Next run `m11bench` (queued after the evaluations):** the same new warm-up
checkpoint, benchmark with the *round-3* recipe (no exploration buffer). It
separates the two things m10 changed on the hard worlds: a better starting
policy (77% vs 60%) and exploration rows in the benchmark batches. If m11 lands
near or above round 3's 14 kills, the exploration data belongs in the warm-up
only; if it also regresses, the stronger warm-up policy itself is what walks
into pits.

### m10 checkpoint evaluation (10 episodes per cell, `eval/m10/`)

| World | greedy | veto planner | argmax planner |
|---|---|---|---|
| training mix | 1 kill, −13.1 (1 pit, 1 lava) | 0, −45.8 (1 pit) | 0, −50.0 (2 pits) |
| plains (lava) | 0, −33.0 | 1 kill, −21.2 (2 pits, 1 lava) | 1 kill, −20.3 (2 pits, 2 lava) |
| **forest (held out)** | **1 kill**, −25.7 (2 pits) | 0, −39.0 (1 pit) | 0, −48.8 (6 pits) |

Round 3's best checkpoint on the same cells: training mix 3 kills in 20 (+19),
plains 0 (−17), forest 0 (−27), and no agent of any round had ever killed in
the forest. The m10 checkpoint is weaker on the training mix and comparable
elsewhere, and scored the first held-out-forest kill. The planners do not help:
the argmax planner still loses by 20–37 reward per episode on every world, so
the exploration data did not make the world model's action ranking good enough
to plan with (the offline scorecard said the same: return correlation 0.3 at
eight steps). The veto planner is level with greedy within noise, as in round 3.

### The m10 world models on the offline scorecard (pooled held-out, k = 1 / 4 / 8)

| checkpoint | bear | dist | inrng | R_cor | kill% | AUCh | tk/cp |
|---|---|---|---|---|---|---|---|
| round 3 best (m8haz) | 0.07 / 0.05 / −0.01 | 0.19 / 0.17 / 0.15 | 0.54 / 0.54 / 0.54 | 0.31 / 0.18 / 0.18 | 6 / 0 / 7 | 0.86 / 0.65 / 0.59 | 2.94 / 1.96 / 1.69 |
| m10 warm-up (20k) | 0.39 / 0.35 / 0.26 | 0.42 / 0.38 / 0.33 | 0.72 / 0.64 / 0.63 | 0.70 / 0.30 / 0.28 | 6 / 7 / 7 | 0.43 / 0.79 / 0.75 | 1.95 / 1.34 / 1.20 |
| m10 benchmark (70k) | **0.47 / 0.41 / 0.31** | **0.56 / 0.51 / 0.43** | **0.74 / 0.63 / 0.62** | 0.64 / 0.31 / 0.30 | 22 / 7 / 0 | 0.46 / 0.81 / 0.77 | **1.89 / 1.31 / 1.17** |

As a *world model*, m10 is the best this project has had: the dream reads the
cow's bearing, distance and range on held-out data of every kind where the
round-3 model read almost nothing, and the benchmark checkpoint is better still.
The policy trained on it won the flat warm-up (77%) and lost the biome
benchmark (6 kills, 20 pit deaths). The gap between dream quality and policy
quality on the hard worlds is the finding of the night: the imagination
training signal on the biomes is optimistic by +0.2 reward/step (round 3: −0.1)
and the actor it produces moves confidently into hazards the latent does not
represent (hazard readout ≈ 0 for every model; the hazard aux target did not
change that offline). One stubborn counterfactual: with the cow in range the
reward head prefers `back` to `fwd` by 2.6–3.7 reward (round 3: 1.1), which the
exploration data did not fix. It is a model error, not a shaping artefact: the
approach term pays +1 per block closed and charges the same per block opened, so
stepping back with the cow in range loses reward. The states "in range, then
`back`" are still almost absent from the data (the teacher attacks in range, and
30% random actions rarely land there), so the next-latent reward head
extrapolates from the surrounding "about to score" states. Counterfactual
coverage has to be targeted at exactly these states to be fixed.

### m11bench (12:56–16:32): the new warm-up alone does not transfer either

Same m10 warm-up checkpoint, round-3 benchmark recipe (no exploration rows):
**3 kills in 62 episodes**, kills per 10: 0 0 1 1 1 0 0, mean reward by thirds
−17 / −13 / −12, 49 timeouts and **13 pit deaths**; by biome desert 1 / 16,
plains 1 / 13, tundra 1 / 16, meadow 0 / 17. The model is honest throughout
(optimism gap −0.01 → 0.00, round 3: −0.03 → −0.10), teacher match 0.87 → 0.93,
entropy 0.66 → 0.71. So the two things m10 changed on the hard worlds separate
as follows:

| benchmark run | warm-up policy | exploration rows | kills / eps | pit deaths | reward, thirds |
|---|---|---|---|---|---|
| round 3 (m6bench) | 60% | no | 14 / 60 | 5 | −13 / −8 / +43 |
| m10bench | 77% | yes (25%) | 6 / 73 | 20 | −26 / −23 / −32 |
| m11bench | 77% | no | 3 / 62 | 13 | −17 / −13 / −12 |

The stronger flat-arena policy is worse on the biomes with or without the
exploration data; the exploration rows add optimism and more pit deaths but
also the only tundra kills (4). The 77% warm-up policy is a confident mover
(45% locomotion) tuned to a flat walled arena with one cow, and on terrain with
pits that confidence is a liability; round 3's 60% policy, which mostly turned
in place, was accidentally safer. Round 3's benchmark gains came late (most
kills after 33k steps) and have a single run behind them, so part of the
difference may also be run-to-run variance; two runs here against one there is
not enough to call the direction, but neither new run shows round 3's upward
reward trend.

### m11 checkpoint evaluation (10 episodes per cell, `eval/m11/`)

| World | greedy | veto planner | argmax planner |
|---|---|---|---|
| training mix | 0 kills, −39.0 (1 pit) | 0, −24.6 | 0, −43.8 (6 pits, 1 lava) |
| plains (lava) | 0, −31.0 (1 pit) | 0, −16.7 (1 pit, 1 lava) | 0, −28.4 (3 pits) |
| forest (held out) | 0, −66.0 (6 pits) | 0, −35.2 (6 pits) | 0, −38.0 (4 pits) |

No kills in any cell. The veto planner beats greedy on all three worlds here
(+14, +14, +31 reward) with the same or fewer hazard deaths, the clearest
veto-planner result so far, but with 10 episodes per cell it is still a weak
signal. All training stopped 17:50; the Minecraft clients on ports 10010–10012
were left running for inspection.

## 6. What this round established

1. **A world-model scorecard that works offline** (`evaluation/wm_scorecard.py`,
   4 minutes per variant, no Malmo), with the readout fit per data tag and
   open-loop dreams of 1–15 steps. Its calibration note matters: on teacher
   data the future bearing is nearly unpredictable past 4 steps because the
   teacher always re-aims, so distance, in-range, return correlation, kill
   recall and the hazard AUC are the columns to judge by.
2. **Exploration data is what the world model was missing.** The round-3 model
   was a specialist of its own trajectories (token ratio 2.9 vs 1.9, forest 3.3
   vs 2.5). With noisy-teacher, random and hazard episodes in a quarter of the
   batches, the m10 models read the cow's bearing, distance and range from the
   dream on every held-out distribution (0.47 / 0.56 / 0.74 at one step vs
   0.07 / 0.19 / 0.54), and the warm-up policy trained on them reached **77%
   kills (91% in the second half)** against 60–67% in round 3 and 52% for PPO.
3. **Architecture and loss knobs did not move the needle** at this data scale:
   8×8 token grid (better tokens, worse reward metrics), overshooting, KL
   balancing, two-hot reward, kill weighting, variance-weighted tokens, 64-step
   windows, deter 512 are all within two-seed noise. Implemented and left off.
4. **Dream quality did not translate into benchmark kills.** Both new benchmark
   runs (with and without exploration rows) scored 3–6 kills in 60–73 episodes
   against round 3's 14, with 13–20 pit deaths against 5. The better flat-arena
   hunter moves more and dies in pits; the hazard offset is unobservable enough
   that an aux target did not make the latent encode it offline. The argmax
   planner still loses by 20–37 reward per episode on every world, so the
   action ranking in the dream is still not good enough to plan with. One
   first: the m10 checkpoint scored the first held-out-forest kill of any agent.
5. **Open, in order of leverage:** (a) hazard perception, since every model's
   hazard readout is ≈ 0 and pits now decide the benchmark; (b) a benchmark
   warm-up on the biomes themselves rather than the flat arena, so the strong
   policy learns where it will be tested; (c) counterfactual coverage targeted
   at "in range, then a non-attack action", where the reward head is still
   wrong by 2–4 reward; (d) two or three seeds per benchmark before reading
   any kill count, since round 3's 14 rests on one run.

Code added this round, all default-off unless noted: `evaluation/wm_scorecard.py`;
demo generator `--epsilon`, `--random`, `--seed`, hazard + world-seed fields;
`VWM_OVERSHOOT_K/SCALE/PRIV`, `VWM_TOKEN_WEIGHT`, `VWM_KILL_WEIGHT`,
`VWM_REWARD_TWOHOT/BINS`, `WM_KL_BALANCE`, `VWM_HAZARD_AUX/W_HAZARD`;
`HAZARD_DEMO_OUTCOMES` (exploration buffer, also in demo-only pretraining);
`PLAN_DURING_TRAINING` (training-time veto planner, smoke-tested, not run live);
cached-hub fallback in `models/frozen_encoder.py`. Scores: `offline/`;
training CSVs: `training/`; evaluations: `eval/m10/`, `eval/m11/`.
New data (not in git, `/tmp/claude-1000/mc/demos/`): six recorded sets plus the
merged `explore` set (156 episodes, 38.5k steps) and the forest probe.
