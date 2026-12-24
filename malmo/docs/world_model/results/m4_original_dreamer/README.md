# Round 5 (2026-11-11): the original DreamerV1 as a baseline

Question: how does our improved agent compare with the original DreamerV1,
as published (Hafner, Lillicrap, Ba, Norouzi, *Dream to Control*, ICLR 2020),
on the same task, worlds, rewards, budgets and evaluation?

## 1. The baseline (`malmo/rl/algos/dreamer_v1.py`, `--algo dreamer_v1`)

A separate agent, not a configuration of ours, so nothing we added can leak in.
It reuses the existing 64×64 conv encoder/decoder and RSSM classes and the
sequence replay buffer; the actor-critic is new
(`models/tanh_gaussian_actor_critic.py`).

| | original DreamerV1 (this baseline) | our agent (round 3/4 recipe) |
|---|---|---|
| observation | 64×64 RGB only (camera frame downscaled) | frozen DINOv2 tokens (17×384) + 11 proprio values |
| actions | continuous 6-vector [move, strafe, turn, pitch, attack, jump] in [−1, 1] | 12 discrete presets |
| world model | conv autoencoder, RSSM 200 deterministic + 30 Gaussian, hidden 200; pixel MSE + reward MSE + KL, free nats 3, scale 1; no continuation head (γ = 0.99 fixed) | token reconstruction, RSSM 256 + 32, KL scale 0.1 / free nats 3, continuation head, 5-head reward ensemble on the next latent, symlog reward, privileged aux head |
| actor | tanh-Gaussian, 4×400; loss = −λ-return backpropagated through dynamics and reward (horizon 15, λ 0.95); no entropy bonus | categorical, REINFORCE on normalised λ-returns (horizon 8), reward pessimism, slow critic, entropy bonus |
| critic | 3×400, regressed to λ-returns, no target | slow (EMA) critic |
| data | random prefill 5,000 steps, Gaussian exploration noise 0.3; 100 gradient steps per 1,000 collected steps, batches 50 × 50 | demos (world-model pretraining, BC warm start, constant BC anchor), exploration buffer (round 4) |
| optimisers | Adam 6e-4 / 8e-5 / 8e-5, eps 1e-7, clip 100 | Adam 3e-4 / 1e-4 |
| extras | none | planner (off at training time) |

Deviations from the paper, forced by the task and stated here:

- **Action repeat 1**, not 2: the environment's control step is already 0.15 s
  (about 7 Hz), coarser than DMC with repeat 2; repeating would halve the
  decisions per budget for no reason the paper had.
- **Attack and jump are binary** in Minecraft; the continuous dimension is
  thresholded at 0. Kills require attack > 0 while aligned and in range.
- Episodes end on kills, pits, lava and timeouts; the baseline has no
  continuation model (the paper's default), so its dreams do not know about
  episode ends.
- Frames are downscaled from the 224×224 camera to 64×64 by area interpolation.

Continuous actions needed one environment change: `hunting_env._take_action`
accepts a vector and maps it to the same Malmo commands the discrete presets
use (`move`, `strafe`, `turn`, `pitch`, `attack`, `jump`); `env_client.step`
sends a float list. The discrete path is untouched. Smoke tests:
`tests/smoke_dreamer_v1.py` (offline) and a 400-step live run (`v1smoke`).

## 2. Protocol

Identical to rounds 3 and 4 for our agent: flat-arena warm-up for 20k
environment steps on 3 clients, then the four-biome benchmark for 50k steps
from the warm-up checkpoint, then greedy evaluation (10 episodes per world:
training mix, plains, held-out forest). The baseline learns from scratch with
its random prefill, as the paper does; it has no demonstrations because the
method has none. Our agent's numbers come from the existing runs.

Two seeds of the baseline (`v1a`, `v1b`) if time allows. Logs:
`training/` (episode and update CSVs), `eval/`.

## 3. Log of everything tried

- 13:40 implemented `dreamer_v1.py`, the tanh-Gaussian actor-critic, the
  continuous action path (env, client, evaluator), `--seed` in `train.py`,
  `apply_v1_settings` (RSSM 200+30, hidden 200) and the `V1_*` config block.
- 14:00 offline smoke test passed (collection, prefill, updates with finite
  losses, checkpoint round-trip, evaluation acting, client encoding).
- 14:05 first live smoke failed twice on harness details (unknown `V1_*`
  config keys; `is_video` not including the new algo), fixed; 14:10 live
  smoke run of 400 steps on the flat arena passed (two 200-step episodes,
  updates ran).
- 14:12 `v1a` started (seed 0): warm-up → benchmark → evaluation chained.
- 14:27 first training phase after the 5,000-step prefill; pace 1,000 steps
  + 100 updates per 3 minutes (about 4 h per seed for warm-up, benchmark and
  evaluation). Actor pre-tanh entropy fell from 18 (init std 5) to 2.2 after
  the first 100 updates, as the dynamics-backprop objective sharpens the policy.
- 14:40 queued `v1b` (seed 1) and then arm B: our agent with every round-3/4
  improvement switched off (no aux head, single reward head on (state, action),
  no symlog, KL scale 1 / free nats 3, no return normalisation, no slow critic,
  no pessimism, horizon 15, no BC anchor, co-trained BC warm start), same
  demos and budget. Round 2's `m3warm`/`m3bench` were this configuration on
  older code (1% warm-up, 2 benchmark kills); arm B re-measures it on the
  current code.
- 15:18 `v1a` warm-up finished: **0 kills in 99 episodes**, mean reward −12.4
  (last 30 episodes −9.0; the shaping terms improve a little as the policy
  learns to face and approach the cow, but it never lands a kill). Our agent
  on the same protocol: 77% (round 4), 60–67% (round 3); PPO 52%. World-model
  diagnostics by training phase (`training/*v1awarm*updates.csv`):

  | phase | wm_image | wm_reward | wm_kl | imag_return | imag_reward | actor_entropy | real_reward_ema |
  |---|---|---|---|---|---|---|---|
  | 1 | 0.005 | 0.092 | 8.82 | 3.5 | 0.070 | 2.2 | −0.064 |
  | 9 | 0.003 | 0.205 | 7.58 | 6.5 | 0.002 | −17.3 | −0.042 |
  | 16 | 0.002 | 0.263 | 6.39 | 10.7 | 0.039 | −19.9 | −0.054 |

  The pixel model reconstructs well (0.002 per pixel) and its KL sits well
  above the 3 free nats, the reward loss grows as the shaping rewards become
  less predictable, and the imagined return climbs to +10.7 while the real
  reward per step stays at −0.05: the dynamics-backprop actor is optimising a
  reward model that over-promises, with a policy that has collapsed to near
  deterministic (pre-tanh entropy −20) and relies on the 0.3 exploration noise.
- 18:11 `v1a` benchmark finished: **0 kills in 96 episodes**, 48,489 steps,
  mean reward by thirds −54 / −45 / −39; outcomes 48 pit deaths, 37 timeouts,
  7 mission-ended, 2 falls, 2 lava. The reward trend is the shaping terms
  only. World model by phase: pixel error flat at 0.006, KL climbing from 10
  to 20 nats (the pixel posterior carries far more than the prior can
  predict on natural terrain), reward loss 0.09 → 0.26, imagined return
  spiking to +75 mid-run while real reward per step is −0.09: the
  dynamics-backprop actor exploits a reward model that has no continuation
  head and no notion of pits, and half the episodes end in one. Policy entropy
  (pre-tanh) −33 → −42, i.e. fully deterministic apart from the exploration
  noise. Evaluation (greedy = mode action) running.
- 18:27 `v1a` evaluation (10 episodes per world, mode action): training mix
  0 kills, −40.6 (7 pits); plains 0, −42.3 (4 pits, 2 lava); forest 0, −53.7
  (6 pits). `v1b` (seed 1) started 18:28.
- 19:33 `v1b` (seed 1) warm-up finished: **4 kills in 100 episodes (4%)**, kills
  per 10: 0 0 0 0 0 0 0 0 2 2, mean reward −4.6 (last 30: +19.0). Unlike
  seed 0, this seed started landing kills in its last fifth: the original can
  learn the flat-arena hunt with a favourable seed, slowly. Benchmark started.
- 22:51 `v1b` benchmark finished: **0 kills in 104 episodes**, reward by thirds
  −48 / −45 / −34, 51 pit deaths, 32 timeouts, 18 mission-ended, 3 lava.
  Evaluation: training mix **1 kill**, −20.4 (4 pits, 1 lava); plains 0, −30.3
  (2 pits, 3 lava); forest 0, −62.7 (4 pits). Arm B started 22:51.

- 00:45 arm B warm-up finished: **0 kills in 99 episodes**, mean reward −18.8
  (last 30: −17.8), BC warm start at 81% teacher match. Same inputs as our
  agent (DINOv2 tokens + proprio, discrete actions) and the same demos, with
  every round-3/4 change off; round 2 measured 1 / 99 for this configuration
  on older code. So the 0% → 60–77% warm-up gap is the algorithmic changes
  (aux head, KL weighting, next-latent reward ensemble, return normalisation,
  slow critic, frozen-model BC with an anchor, exploration data), not the
  representation. Benchmark started 00:45.
- 04:40 arm B benchmark finished: **1 kill in 63 episodes**, reward by thirds
  −56 / −58 / −35, 50 timeouts, 9 pit deaths, 3 mission-ended, 1 lava.
  Evaluation: training mix 0 kills, −40.1; plains 0, −36.1; forest 0, −36.7
  (4 pits). All runs complete; nothing training.
## 4. Comparison table (final)

| | original DreamerV1, seed 0 | original DreamerV1, seed 1 | arm B: our inputs, improvements off | our agent (round 3, m6) | our agent (round 3, seed 2) | our agent (round 4, m10) | PPO (round 2) | PPO (seed 2) |
|---|---|---|---|---|---|---|---|---|
| warm-up kill episodes, flat arena, 20k steps | **0 / 99 (0%)** | **4 / 100 (4%)** | 0 / 99 (0%) | 78 / 129 (60%) | 94 / 140 (67%) | 116 / 150 (77%) | 67 / 130 (52%) | 124 / 162 (77%) |
| warm-up mean reward, last 30 episodes | −9.0 | +19.0 | −17.8 | +105 | +115 | +136 | +86 | +130 |
| benchmark kills, four biomes, 50k steps | **0 / 96** | **0 / 104** | 1 / 63 | 14 / 60 | 8 / 64 | 6 / 73 | 12 / 60 | 6 / 65 |
| benchmark mean reward, first → last third | −54 → −39 | −48 → −34 | −56 → −35 | −13 → +43 | −17 → +12 | −26 → −32 | +47 → −22 | −4 → −9 |
| benchmark pit deaths | 48 | 51 | 9 | 5 | 13 | 20 | 10 | 15 |
| eval kills, training mix (10 eps) | 0, −40.6 | 1, −20.4 | 0, −40.1 | 3 in 20, +19 | **1, +5.9** | 1, −13 | 0, −49 | **0, −23.3** |
| eval kills, plains | 0, −42.3 | 0, −30.3 | 0, −36.1 | 0, −17 | **0, −26.5** | 0, −33 | 0, −29 | **0, −22.4** |
| eval kills, held-out forest | 0, −53.7 | 0, −62.7 | 0, −36.7 | 0, −27 | **0, −32.6** | 1, −26 | 0, −22 | **0, −24.0** |

Our agent's columns are the existing runs on the identical protocol (round 3
`m6warm`/`m6bench`, round 4 `m10warm`/`m10bench`, PPO from round 2); their
logs are in `../m2_demo_warmstart/round3/` and `../m3_world_model/`.

**Seed-2 replicates (2026-11-29).** Same protocol, `train.py --seed 2`, 3
clients per arm, both arms run at the same time.
- Ours: the round-3 replicate warm-up `m6warm_s2` (2026-11-04) followed by a
  new benchmark `m6bench_s2r` (the Nov 4 one was stopped after 7 episodes),
  with `--cfg DEMO_BC_DECAY=False` to keep the constant BC anchor that m6bench
  had.
- PPO: new warm-up `m3warm_s2` (500 BC steps on the same demos) and benchmark
  `m3bench_s2`, with `--cfg VWM_PRIV_AUX=False` to match the round-2 PPO (no
  aux head).
- Logs: `seed2/` in this folder (`m6warm_s2`, `m6bench_s2r`, `m3warm_s2`,
  `m3bench_s2`; episode and update CSVs, copied out of the gitignored
  `malmo/rl/logs/`).

**Seed-2 evaluations (2026-12-12).** The three "not run" cells per arm above
are now filled. Greedy, 10 episodes per world, checkpoints
`..._m6bench_s2r_ep206_final.pt` and `..._m3bench_s2_ep229_final.pt` (the
latter needs `--cfg VWM_PRIV_AUX=False`, the flag it was trained with, or the
state dict will not load). Per-episode CSVs in `seed2/eval/ours/` and
`seed2/eval/ppo/`.

| | ours, seed 2 | PPO, seed 2 |
|---|---|---|
| training mix | **1 kill**, +5.9 (2 pits) | 0, −23.3 |
| plains | 0, −26.5 (2 lava) | 0, −22.4 |
| held-out forest | 0, −32.6 (3 pits) | 0, −24.0 |
| total, 30 episodes | **1 kill**, −17.7, 7 hazard deaths | 0 kills, −23.2, 0 hazard deaths |

Same shape as seed 0: ours is the only arm with an evaluation kill and the
only positive cell anywhere (+5.9 against −23.3 on the training mix). PPO
timed out in **30 of 30** episodes with no hazard deaths and reward clustered
at −22 to −24. Against the −18 floor that a 900-step episode pays in step
penalty alone, that means its net approach reward was slightly *negative*: it
is not hunting and dying, it is idling safely. Ours pays for its kill with 7
hazard deaths, the same trade the benchmark shows.

Run notes, for anyone repeating this. Malmo clients bind one port above the
one requested when a stale socket lingers, and a client that loses a mission
mid-cell stays wedged until it is restarted, so verify the real port map
(`ss -ltnp`) rather than trusting `-port`. A load spike from an unrelated job
crashed the first PPO attempt at 7/10 in all three cells; because
`evaluate_hunting.py` wrote its CSV only at the end, all 21 finished episodes
were lost. It now writes and flushes each row as the episode ends.

The PPO round-2 pit deaths (10) and warm-up reward (+86) are counted from its
episode log. "Pit deaths" counts only `stuck_in_pit` outcomes in every column.

**Two seeds each, round 3 vs PPO:**

| | ours (round 3) | PPO |
|---|---|---|
| warm-up kill episodes | 60%, 67% (mean 64%) | 52%, 77% (mean 64%) |
| benchmark kills | 14 + 8 = **22 / 124** | 12 + 6 = **18 / 125** |
| benchmark pit deaths | 5 + 13 = **18** | 10 + 15 = **25** |
| benchmark reward, last third | +43, +12 | −22, −9 |

The warm-up is a tie. On the four biomes our agent has more kills and fewer
pit deaths than PPO in each seed, and its reward ends positive in both seeds
where PPO's ends negative. Run-to-run variance is large for both agents (14
vs 8 kills from the same recipe).

## 5. Reading

1. **The baseline metric.** On this task, with the same worlds, rewards,
   step budgets and evaluation, the original DreamerV1 (as published, pixels
   and continuous control, two seeds) scores **0% and 4% kill episodes on the
   flat-arena warm-up, 0 kills in 96 and 104 benchmark episodes on the four
   biomes, and 1 kill in 60 evaluation episodes**, with benchmark reward
   around −45 and half of its benchmark episodes ending in a pit. Our agent
   scores 60–77% on the warm-up, 6–14 benchmark kills with reward up to +43,
   and 1–3 evaluation kills per 10–20 episodes. PPO on our inputs sits at 52%
   and 12.
2. **The gap is the algorithm, not the inputs.** Arm B gives our agent's
   inputs (DINOv2 tokens, proprio, discrete actions) and demonstrations to a
   plain DreamerV1 learner and lands at 0% / 1 benchmark kill, next to the
   pixel original. Every improvement that separates arm B from our agent is a
   training-time change: privileged aux labels, KL re-weighting, reward heads
   on the next latent with an ensemble and pessimism, return normalisation,
   slow critic, frozen-model behaviour cloning with an anchor, and
   (round 4) exploration data in the world-model batches.
3. **Why the original fails here**, from its own diagnostics: its policy
   collapses to a deterministic tanh-Gaussian within the first few hundred
   updates (no entropy term; pre-tanh entropy −20 to −42) and explores only
   through the 0.3 noise; its reward model has no continuation head and
   never sees a kill, so the dynamics-backprop actor optimises shaping terms
   and walks into pits (48–51 of ~100 benchmark episodes); and a kill needs a
   thresholded attack while aligned and in range, which a noisy continuous
   policy rarely produces. Seed 1 shows the method is not incapable, just
   slow: 4 flat-arena kills in its last 20 warm-up episodes.
4. **Caveats.** Two seeds of the baseline and one of arm B, against one or
   two of ours. The baseline's deviations from the paper (action repeat 1,
   binary attack and jump, 64×64 downscale of a 224×224 camera) are stated in
   §1; none of them favours our agent. The baseline has no demonstrations
   because the published method has none; arm B shows that giving it ours
   does not change the outcome.
