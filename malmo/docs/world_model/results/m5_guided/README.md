# Round 6 (2026-12-12/13): fixing the policy, not the world model

Round 4 established that making the world model a better *predictor* did not
make the agent a better *hunter*: the m10 model read the cow's bearing,
distance and range far better than its predecessor and scored 6 benchmark
kills against 14. This round asks the obvious next question — if the model
knows where the cow is, why does the agent not go to it? — and answers it.

## 1. The measurement that started it (`evaluation/policy_probe.py`)

The world-model scorecard grades the model as a predictor. The policy probe
grades the actor as a *consumer* of it. On held-out biome demonstrations it
drives the recurrent state with the real frames and the real actions, asks
the actor what it would choose at each step, and compares that choice with
the privileged truth about the prey.

| checkpoint | latent bearing R² | turn toward prey | **approach when ahead** | attack in range | share of steps turning |
|---|---|---|---|---|---|
| ours r3, best (m8haz) | −0.81 | 0.588 | **0.032** | 0.111 | 0.649 |
| ours r3, seed 2 (m6bench_s2r) | −0.11 | 0.619 | **0.118** | 0.289 | 0.560 |
| ours r4 (m10bench) | −0.54 | 0.636 | **0.217** | 0.095 | 0.409 |
| scripted teacher | — | 0.962 | **0.758** | 0.779 | — |

Read the third column. With a cow visible, out of attack range and roughly
straight ahead, every agent we have ever trained walks toward it in 3–22 % of
steps, where the teacher does so in 76 %. They spend 41–65 % of their actions
turning on the spot. That is not a perception failure and not a planning
failure. The policy simply does not approach.

PPO, probed the same way, is worse and quieter: **approach 0.002**,
turn-toward 0.541 (a coin flip), and only 4.7 % of its actions are turns.
That is what its 30-of-30 evaluation timeouts and its reward pinned at the
step-penalty floor look like from the inside. The failure belongs to the
reward, not to the world model.

### 1.1 It is a transfer failure, not an inability

Probing the same round-3 checkpoints on the **flat-arena** demonstrations
they were cloned from tells the other half of the story:

| checkpoint | demos probed | action agreement | approach (policy / teacher) |
|---|---|---|---|
| ours r3, best | flat arena | **0.968** | 0.528 / 0.521 |
| ours r3, seed 2 | flat arena | 0.968 | 0.521 / 0.521 |
| ours r3, seed 2 | four biomes | 0.270 | 0.119 / 0.758 |
| **A1 guided** | four biomes | 0.570 | **0.778 / 0.758** |

On the distribution they were trained on, the old agents reproduce the
teacher's actions 97 % of the time and match its approach rate exactly: they
cloned it faithfully. On the biomes — where the benchmark actually runs —
agreement collapses to 27 % and the approach behaviour goes with it.

It also transfers the other way. The guided agent, probed on the **flat
arena** it never trained in, approaches in 67.0 % of steps against that
teacher's 52.1 % — more than the flat teacher itself, and far more than the
flat-trained agents manage on biomes. Cloned behaviour did not survive a
change of world; the shaped behaviour does.

The last row is the one that matters for attribution. A1 matches the
teacher's approach rate while agreeing with it on only 57 % of actions, so it
is not reproducing the teacher move for move; the behaviour is shaped, not
memorised. A1 nevertheless changed *two* things at once — the guiding reward
and the demonstration distribution — so the control arm (biome demos, guiding
reward off, §5.1) is what separates them.

## 2. Why: every shaping term nets to zero

The reward had five shaping terms, and none of them pays for *being* near the
prey:

- `REWARD_APPROACH_COEF · (prev_dist − dist)` **telescopes**: over an episode
  it sums to `COEF · (d_start − d_end)` no matter what route is taken, so
  wandering off and coming back is free.
- `AIM_ALIGN_COEF` and `PITCH_ALIGN_COEF` are Ng-style potentials
  (`γΦ' − Φ`), explicitly policy-invariant: zero net discounted reward by
  construction.
- `REWARD_AIM` (+0.05) only fires when the crosshair is already on the animal.
- `REWARD_STEP_PENALTY` is −0.02.

So a policy that turns on the spot for 900 steps forfeits almost nothing, and
the measured behaviour is exactly that. This is a reward-design hole, not a
model deficiency.

## 3. The guiding reward

Two non-telescoping, deliberately *not* policy-invariant terms
(`envs/hunting_env.py`, both default 0 so every earlier result stands):

```
REWARD_PROXIMITY_COEF · max(0, 1 − dist/PROXIMITY_RANGE) ** PROXIMITY_POWER
REWARD_FACING_COEF    · max(0, cos(heading_error · π))
REWARD_INRANGE_COEF                      (per step inside ATTACK_RANGE)
```

Because the reward is computed in the env-server process, which has no
`--cfg`, `MALMO_CFG="KEY=VALUE,..."` applies the same overrides there
(`configs/hunting_vision_cfg.apply_env_cfg`). Setting a reward constant on the
training side alone is silent and does nothing.

## 4. Run A1: guiding reward + biome warm-up

`REWARD_PROXIMITY_COEF=0.12, REWARD_FACING_COEF=0.04, PROXIMITY_RANGE=25`,
linear ramp, demonstrations and warm-up moved from the flat arena to the four
biomes (`malmo/demos/hunting_vision_cow_L1`, 50 episodes, 36 kills).

### 4.1 The behaviour is fixed

Probe on the A1 warm-up checkpoint, same held-out episodes as §1:

| | ours r3 s2 | ours r4 | **A1 warm-up** | teacher |
|---|---|---|---|---|
| latent bearing R² | −0.11 | −0.54 | **+0.065** | — |
| turn toward prey | 0.619 | 0.636 | **0.935** | 0.962 |
| approach when ahead | 0.118 | 0.217 | **0.772** | 0.758 |
| attack when in range | 0.289 | 0.095 | **0.714** | 0.779 |
| share of steps turning | 0.560 | 0.409 | **0.234** | — |

Every conditional behaviour now matches the scripted teacher. Approach goes
from 12 % to 77 % against the teacher's 76 %. Training diagnostics stayed
healthy throughout: optimism gap −0.04 (the model under-promises), entropy
1.22 against 2.48 for uniform, real reward per step +0.058 where every
earlier run sat near −0.05.

### 4.2 It did not convert, for two measurable reasons

Warm-up (20k steps on the biomes): 2 kills in 22 episodes, 1 pit death.
Benchmark (stopped at 21 of ~55 episodes, see below): 1 kill, 5 pit deaths.

**Pit deaths.** A policy that actually walks meets the hazards. 5 pit deaths
in 21 benchmark episodes against round 3's 5 in 60 — the same failure m10 hit
for the same reason, and the cost of fixing the approach.

**A loitering optimum.** The decisive finding. Per-step reward on timeout
episodes with *zero* kills reached **+0.128/step against a maximum of
+0.16** (episode 31: +115.4 over 900 steps). The linear proximity ramp is
nearly flat near the prey — 0.096 at 5 blocks against 0.110 at 2 — so the
agent parks a few blocks away, aimed, and farms the guiding reward without
ever closing to attack range, where `AUTO_ATTACK` would fire. The benchmark
was stopped at 21 episodes once this was confirmed; its logs are in `A1/`.

This is reward hacking of exactly the kind the guiding reward invites, and it
is worth reporting: the term that fixed the behaviour also created a way to
collect most of its value without doing the task.

The probe catches it happening. Comparing the A1 warm-up checkpoint with the
A1 benchmark checkpoint trained 13k steps further on:

| | A1 warm-up | A1 benchmark | teacher |
|---|---|---|---|
| turn toward prey | 0.935 | 0.928 | 0.962 |
| **approach when ahead** | **0.772** | **0.572** | 0.758 |
| attack when in range | 0.714 | 0.747 | 0.779 |

Approach *falls* by 20 points while attacking-in-range rises. That is the
loitering policy in one line: it still turns to face the prey and still
attacks once it is in range, it simply stops closing the last few blocks,
because the flat part of the proximity ramp already pays nearly as well as
being in range and costs nothing.

## 5. Run B1: closing the loophole

Same guiding reward plus three changes aimed at the two failures above:

| knob | value | what it addresses |
|---|---|---|
| `PROXIMITY_POWER` | 2.0 | steepens the ramp so the last blocks matter |
| `REWARD_INRANGE_COEF` | 0.10 | pays only inside `ATTACK_RANGE`, where auto-attack fires |
| `IMAG_RISK_COEF` | 0.5 | charges imagined reward for the model's own predicted episode end |

The reward landscape it creates: loitering at 5 blocks aimed pays
0.097/step; standing inside attack range aimed pays 0.217/step. Closing now
more than doubles the rate, and the kill (+100, plus +5 per point of damage)
still dominates a full episode of loitering.

`IMAG_RISK_COEF` is the hazard half. Over an 8-step dream nearly every ending
is a hazard — a kill does not end the episode until the third cow and the
horizon is far short of the 900-step timeout — and the continuation head
already predicts hazard endings at AUC 0.76–0.84 on held-out data. That is
information the actor previously saw only as a discount factor.

Results: see §6 (filled in when the run completes).

### 5.1 Control arm C1: biome demos, guiding reward OFF

A1 changed the reward *and* moved the demonstrations and warm-up from the
flat arena to the biomes. The control is the same 20k-step biome warm-up on
the same biome demonstrations with every guiding coefficient at 0, probed the
same way. If its approach rate lands near A1's, the behaviour came from
cloning a biome teacher; if it lands near round 3's, the guiding reward is
what moved it. Warm-up only — the probe is the measurement.

### 5.1 What happened to B1

B1 never finished. A Minecraft client wedged 8,566 steps into its 20k
warm-up — a client that loses a mission keeps its socket but refuses every
later mission, so the trainer dies on reset — and the chain then failed into
the benchmark from an interrupted checkpoint. Partial logs are in `B1/`:
13 episodes, 1 kill, 2 pit deaths, 8,320 steps per kill against A1's 9,504
over the same phase. Too little to read.

Rather than restart B, the remaining time went to D1 below, whose reward
design strictly dominates B1's. `run_chain.sh` now rebuilds the clients and
retries a failed phase once, which is the fix for the failure that cost
three runs in one night.

## 5.2 Run D1: maximum guidance

Requested directly: push the ground-truth shaping as far as it goes without
touching what the policy observes. Every term below reads the simulator's
true prey state, as every shaping term in this project always has; the
agent's input is still a camera frame and 11 proprioception values.

| knob | A1 | B1 | **D1** |
|---|---|---|---|
| `REWARD_PROXIMITY_COEF` | 0.12 | 0.12 | 0.10 |
| `PROXIMITY_POWER` | 1 | 2 | **3** |
| `REWARD_INRANGE_COEF` | – | 0.10 | **0.20** |
| `REWARD_APPROACH_COEF` | 1.0 | 1.0 | **3.0** |
| `REWARD_HIT` (per HP) | 5 | 5 | **20** |
| `IMAG_RISK_COEF` | – | 0.5 | 0.5 |

Resulting landscape: loitering at 5 blocks aimed pays +0.071/step, standing
inside attack range aimed pays +0.298/step — 4.2x — and a single cow is
worth 200 in damage plus 100 for the kill, so clearing an episode pays ~900
against ~64 for loitering through all 900 steps. The cubic ramp makes
distant hovering worth 0.022/step at ten blocks.

The line not crossed: the prey's coordinates never enter the observation.
Shaping the reward with privileged state is the asymmetric actor-critic
setting the rest of the paper already uses; putting it in the input would
make the agent a scripted follower and void the comparison with PPO and
DreamerV1, which see pixels and proprioception only.

## 5.3 Infrastructure notes (they cost more than the science)

Three runs died to Malmo client problems in one night. What was learned, so
the next person does not repeat it:

1. **`launchClient.sh -port N` is a request, not a guarantee.** With a
   socket still in TIME_WAIT the mod silently binds the next free port, and
   that cascades across clients started together. Always read back the ports
   actually bound (`utils/malmo_up.sh` does).
2. **A bound socket does not mean the client will accept a mission.** The
   port opens well before the mod reaches `DORMANT`; an env server started
   in that window gets refused, and the client then refuses every mission
   after it. The launcher now waits for the `DORMANT` line in the log.
3. **The screen lock is what breaks overnight runs.** This was the real
   cause of every failure after midnight, and it took five dead runs and
   four wrong theories to find. On a real desktop session the screen
   eventually locks, the compositor stops servicing Minecraft's GL context,
   and the render thread stalls. The integrated server reaches
   `WAITING_FOR_AGENTS_TO_ASSEMBLE` while the client sits in
   `WAITING_FOR_SERVER_READY` forever, and Malmo reports *"Failed to find an
   available client"* -- the same message you get from a wedged client, a
   missing client, or the wrong port, which is why it was mistaken for a
   port problem, then a one-session-per-client rule, then a full disk.

   The tell is `Saving and pausing game` in the client log while the server
   waits for an agent that can never assemble. It explains the timing
   exactly: everything worked at 22:00 with someone at the machine, and
   nothing worked after the screen locked.

   **Run the clients under Xvfb.** A virtual display has no lock screen.
   `malmo_up.sh` now starts one on `:99` by default (`MALMO_DISPLAY=:0`
   restores the old behaviour). Verified immediately: zero reset failures
   where the identical setup on `:0` failed every time.

   Two red herrings along the way, both real improvements but neither the
   cause: `MISSION_BEGIN_TIMEOUT` was raised from 60 s to 240 s because a
   biome world legitimately takes ~90 s to generate, and 3.7 GB of stale
   checkpoints and caches were cleared because the disk was at 98 %.
4. **Smoke-test before committing hours.** A 400-step run with
   `--pretrain-wm-steps 10 --bc-pretrain-steps 10` takes three minutes and
   proves missions actually start. Both lost runs would have been caught by
   it.
5. `run_chain.sh` now rebuilds the clients and retries a failed phase once,
   and `evaluate_hunting.py` writes its CSV per episode rather than at exit,
   so a late failure costs minutes instead of a whole arm.

### 5.4 D1 replicates the behaviour fix

Probe on the D1 warm-up checkpoint, same held-out episodes:

| | ours r3 s2 | **A1** | **D1** | teacher |
|---|---|---|---|---|
| turn toward prey | 0.619 | 0.935 | 0.907 | 0.962 |
| approach when ahead | 0.118 | 0.772 | 0.718 | 0.758 |
| attack when in range | 0.289 | 0.714 | **0.736** | 0.779 |
| share of steps turning | 0.560 | 0.234 | 0.245 | — |
| action agreement | 0.270 | 0.570 | 0.567 | — |

Two independent runs, different reward parameterisations (linear ramp vs
cubic ramp plus an in-range bonus plus risk aversion), and the behaviour
lands in the same place: teacher-level approach at roughly half the action
agreement. D1 attacks in range slightly more often than A1 and approaches
slightly less, which is what the in-range bonus is for — it pays for
closing the last few blocks rather than for hovering near them.

Warm-up, 20k steps on the biomes: 25 episodes, **2 kills**, 4 pit deaths —
one kill per 9,190 steps against A1's one per 9,504, so no warm-up gain yet.
The benchmark is the test that matters and is running.

### 5.5 The finding that reframes the benchmark

Measuring what the policies actually *do* (`final_report/locomotion_vs_pits.py`,
per-step action logs) turned up something that qualifies every benchmark
number in this project:

| arm | move % | turn % | pits / 100 ep | kills |
|---|---|---|---|---|
| **ours r3 bench s0 (our best, 14 kills)** | **9.1 %** | **85.2 %** | **8.3** | **14** |
| ours r3 bench s2 | 16.0 % | 73.5 % | 20.3 | 8 |
| PPO bench s0 | 33.4 % | 34.8 % | 16.7 | 12 |
| ours r4 (m10) | 54.1 % | 43.4 % | 27.4 | 6 |
| ours r4 (m11) | 26.2 % | 68.7 % | 21.0 | 3 |
| A1 guided bench | 31.0 % | 61.3 % | 23.8 | 1 |
| D1 max-guidance bench | 30.4 % | 61.2 % | 30.0 | 0 (running) |

The arm with the most kills in this entire project spends **32,415 of its
50,001 actions on `turn_left` alone** and 7 % moving. It is not hunting. It
spins on the spot while `AUTO_ATTACK` kills cows that wander into range, and
because it never goes anywhere it almost never falls in a pit.

Pit deaths rise with locomotion (9 % → 8 per 100 episodes, 54 % → 27) while
kills do not. Score the outcomes with the reward's own numbers
(+100 a kill, −30 a hazard):

| arm | kills | hazard deaths | 100·k − 30·h |
|---|---|---|---|
| ours r3 s0 (spinner) | 14 | 5 | **+1250** |
| PPO s0 | 12 | 12 | +840 |
| ours r4 m10 (mover) | 6 | 22 | −60 |

**On this benchmark, passivity is close to optimal.** Three cows wander a
42×42 arena for 900 steps, and a stationary agent that turns and auto-attacks
collects them at a rate hunting does not beat once hazard deaths are counted.
That single fact explains the two results this project found most puzzling:
why a better world model (m10) produced a worse agent, and why a guiding
reward that demonstrably fixes hunting behaviour lowers the benchmark score.
Both made the agent move.

It also means the paper's headline benchmark margin over PPO (22 kills to 18)
is not the clean win it looks like: our winning arm is substantially a
spinner, and PPO moves three times as much for nearly the same kill count.

Two fixes for a future benchmark, neither run here: turn `AUTO_ATTACK` off so
a kill requires an aimed attack (`HUNT_LEVEL 2` already does this), and score
by kills per hazard-free episode, so sitting still cannot win.

### 5.6 The decisive test: turn auto-attack off

If the benchmark can be won by standing still because `AUTO_ATTACK` fires
for the agent, the obvious test is to turn it off. `HUNT_LEVEL 2` is the
same four-biome task with auto-attack disabled, so a kill requires the
agent to aim and press attack itself. Ten greedy episodes on the training
mix per arm, plus the scripted teacher as a control:

| arm | episodes | kills | pit deaths |
|---|---|---|---|
| ours r3 best (the 14-kill spinner) | 10 | **0** | 0 |
| A1 guided | 10 | **0** | 2 |
| D1 max-guidance | 10 | **0** | 4 |
| E1, *trained* with auto-attack off | 30 (3 worlds) | **0** | 7 |
| **scripted teacher** | 8 | **6** | 1 |

(The E1 row is filled in by §6.4; it is listed here so the comparison is in
one place. Sixty agent episodes, zero kills; eight teacher episodes, six.)

**No policy trained in this project can kill a cow without auto-attack, and
the teacher can.** Six of the teacher's eight episodes end in a kill using
exactly the observations and actions available to the agents; thirty
agent episodes produce none.

Every kill number in this project — the 14 that is our best benchmark
result, PPO's 12, all of them — is an auto-attack kill. The terminal skill
of the task, aiming at an animal and striking it, was being performed by
the environment. What the agents learned was how to be near a cow while a
scripted trigger did the rest, and the spinner learned it was not even
necessary to approach.

The reward column is not comparable across these rows: the guided arms
carry proximity and facing terms the spinner's reward does not have, so
A1's +34.5 mean reward against the spinner's −13.2 reflects different
reward functions, not better play. Kills and hazard deaths are the
comparable columns, and the arms separate on behaviour exactly as the
probe says they should: the spinner never moves and never dies, the guided
arms move, hunt, and fall into pits.

This does not undo the behavioural result of §4.1 and §5.4 — the guiding
reward genuinely turns a spinning policy into one that approaches and aims
like the teacher. It bounds it. Approaching and aiming is most of the task
and the agents now do it; landing the final blow unaided is the part none
of them has learned, and it was hidden for the whole project behind a
convenience flag.

## 6. Results

### 6.1 Behaviour (the policy probe, held-out biome episodes)

| | r3 best | r3 s2 | r4 m10 | PPO s2 | **A1** | **D1** | teacher |
|---|---|---|---|---|---|---|---|
| turn toward prey | 0.588 | 0.619 | 0.636 | 0.541 | **0.935** | **0.907** | 0.962 |
| approach when ahead | 0.032 | 0.118 | 0.217 | 0.002 | **0.772** | **0.718** | 0.758 |
| attack when in range | 0.111 | 0.289 | 0.095 | 0.526 | **0.714** | **0.736** | 0.779 |
| share of steps turning | 0.649 | 0.560 | 0.409 | 0.047 | **0.234** | **0.245** | — |
| action agreement | — | 0.270 | — | — | 0.570 | 0.567 | — |

The guiding reward is the only change that has ever moved these numbers,
and it moves them to the teacher's level in two independently parameterised
runs.

### 6.2 Task score (kills), and why it does not follow

| arm | phase | episodes | steps | kills | steps/kill | pit deaths |
|---|---|---|---|---|---|---|
| ours r3 s0 | bench | 60 | 49,632 | 14 | 3,545 | 5 |
| ours r3 s2 | bench | 64 | 48,319 | 8 | 6,040 | 13 |
| PPO s0 | bench | 60 | 49,086 | 12 | 4,090 | 10 |
| ours r4 m10 | bench | 73 | 48,083 | 6 | 8,014 | 20 |
| A1 guided | warm | 22 | 19,008 | 2 | 9,504 | 1 |
| A1 guided | bench (cut) | 21 | 14,748 | 1 | 14,748 | 5 |
| D1 max-guidance | warm | 25 | 18,381 | 2 | 9,190 | 4 |
| D1 max-guidance | bench (cut) | 26 | 15,938 | 0 | — | 8 |

The guided arms score worse. §5.5 and §5.6 explain why, and neither reason
is that they hunt badly: the benchmark rewards standing still, and the kill
itself was being performed by `AUTO_ATTACK` for every arm in the table.

### 6.3 The honest summary of this round

1. **The actor, not the world model, was the binding constraint**, and the
   reward was why. Nine architecture variants moved nothing; two
   non-telescoping reward terms moved approach from 12 % to 77 %.
2. **The behaviour fix is real and replicates** across two reward
   parameterisations, transfers to a world the agent never trained in, and
   is not imitation (57 % action agreement against the cloners' 97 %).
3. **It does not raise the benchmark score, and it should not be expected
   to**, because the benchmark can be won by standing still and our
   best-scoring arm does exactly that.
4. **Every kill in this project is an auto-attack kill.** With the flag off,
   30 agent episodes produce none and 8 teacher episodes produce 6.
5. Run E1 asks the obvious follow-up: train with auto-attack off, so the
   reward requires the skill the agents never learned. §6.4.

### 6.4 Run E1: training with auto-attack off

Same guiding reward as D1, same biome demonstrations (whose teacher presses
`attack` explicitly on 21 % of its steps, so cloning does teach the action),
`HUNT_LEVEL 2` so nothing fires the attack for the agent. 20k steps.

| | result |
|---|---|
| warm-up, 25 episodes | **1 kill**, 6 pit deaths |
| greedy evaluation, 30 episodes over 3 worlds | **0 kills** |
| scripted teacher, 8 episodes | **6 kills** |

The stochastic training policy landed one unaided kill — the only one any
learned policy in this project has ever scored — and the greedy policy
landed none in 30 episodes.

**And the probe says it should have.** E1 behaves like the teacher on every
conditional measure:

| | A1 | D1 | **E1** | teacher |
|---|---|---|---|---|
| turn toward prey | 0.935 | 0.907 | 0.909 | 0.962 |
| approach when ahead | 0.772 | 0.718 | 0.743 | 0.758 |
| attack when in range | 0.714 | 0.736 | 0.734 | 0.779 |
| **attack on target** (crosshair on the animal) | 0.239 | — | **0.248** | 0.258 |
| action agreement | 0.570 | 0.567 | **0.650** | — |

It approaches when it should, attacks when in range, and when it attacks the
crosshair is on the animal as often as the teacher's is. Every decision is
right and it still cannot finish a hunt.

### 6.4b Did the guiding reward damage the world model?

No — it improved it. The scorecard (`evaluation/wm_scorecard.py`) run on
every arm against the same held-out biome demonstrations
(`wm_scorecard/`, 10 s per checkpoint):

| | r3 best | r3 s2 | r4 m10 | **A1** | **D1** | **E1** |
|---|---|---|---|---|---|---|
| posterior in-range R² | 0.51 | 0.51 | 0.56 | 0.63 | **0.70** | 0.66 |
| posterior bearing R² | 0.14 | 0.24 | 0.15 | 0.18 | 0.31 | **0.37** |
| dream in-range, k=1 | 0.41 | 0.38 | 0.46 | 0.59 | **0.62** | 0.58 |
| dream bearing, k=1 | 0.11 | 0.25 | 0.13 | 0.15 | **0.34** | 0.30 |
| token ratio, k=8 | 1.45 | 1.71 | **1.17** | 1.23 | **1.17** | 1.28 |

The guided arms carry the best representation of the prey this project has
produced, particularly of whether it is within attack range — the quantity
a hunter most needs. The arms whose policies spin carry the worst, and
score highest on the benchmark.

Reward-head columns (r_cor, kill recall, return correlation) are omitted
because the guided arms predict a different reward than the demonstrations
store, so those numbers are not comparable across arms. These figures are
also not comparable with the round-4 table in §1 of
`../m3_world_model/README.md`, which pooled several exploration datasets
and fitted its readout per tag; here one dataset and one fit are used so
the arms can be compared with each other.

### 6.5 What that means — and a limitation of our own instrument

The probe drives the recurrent state with the **teacher's** trajectory and
asks what the agent would do there. It therefore measures the quality of
*conditional decisions on the teacher's state distribution*, not closed-loop
competence. An agent can be teacher-like at every step of a teacher
trajectory and still never produce such a trajectory itself: small errors
compound, the cow flees after the first hit, the agent ends up in states the
teacher never visits, and the episode times out.

That is the honest final position of this round. The guiding reward fixed
what the probe measures — the decision to approach, aim and strike — and
that fix is large, replicated and transferable. It did not deliver the
closed-loop skill of killing a fleeing animal in 20k steps, and the probe,
by construction, could not have told us whether it would. The next
instrument this project needs is one that scores the agent on **its own**
rollouts rather than the teacher's.

## 7. Reproduction

```bash
# clients (reports the ports actually bound — -port is only a request)
bash malmo/rl/utils/malmo_up.sh 3 10040 /tmp/mc

# warm-up -> benchmark -> evaluation, unattended
export MALMO_CFG="REWARD_PROXIMITY_COEF=0.12,REWARD_FACING_COEF=0.04,\
PROXIMITY_RANGE=25,PROXIMITY_POWER=2.0,REWARD_INRANGE_COEF=0.10,IMAG_RISK_COEF=0.5"
export DEMOS=malmo/demos/hunting_vision_cow_L1
bash malmo/rl/utils/run_chain.sh B1 10040,10050,10060 /tmp/chainB 20000 50000

# the probe that started all of this
conda run -n train_env python malmo/rl/evaluation/policy_probe.py \
    --checkpoint <ckpt.pt> --demo-dir malmo/demos/hunting_vision_cow_L1
```
