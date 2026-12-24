# MalmoRL - Framework for Training RL Agents by extending Microsoft Malmo

A framework for training reinforcement learning agents in Minecraft using Microsoft Malmo. Define a task, pick an algorithm, train, and evaluate.

Built-in tasks include parkour (jumping across gaps), block-bridging, and a hunting world-model line, but the framework is designed to support any Minecraft-based RL task.

---

## Demo: parkour and bridging, with the policy network live

<p align="center">
  <img src="malmo/docs/demo_videos/parkour_policy_replay.gif"
       width="880" alt="Parkour agent next to a live view of its policy network">
</p>

<p align="center">
  <img src="malmo/docs/demo_videos/bridging_policy_replay.gif"
       width="880" alt="Bridging agent next to a live view of its policy network, synced to the clip">
</p>

Each clip plays next to a view of the actor-critic network. The middle panel
is the observation going in (on-ground flag, velocity or inventory, goal
offset, and for bridging the top-down grid of placed blocks) and the hidden
activations it produces. The right panel is the policy's probability over
every action and the critic's value estimate.

The bridging panel is a real replay of the SB3 PPO baseline
(`sb3_bridging_diagonal_x4_baseline`, episode reward +451), synced frame for
frame to the clip: each step shows the policy state just before the action
you see played. The parkour panel is illustrative. It shows the network's
layout and the kind of signals it carries, but its values were not recorded
from the trained policy, and it is not synced to the clip.

Full-resolution versions:
[parkour_policy_replay.mp4](malmo/docs/demo_videos/parkour_policy_replay.mp4) ·
[bridging_policy_replay.mp4](malmo/docs/demo_videos/bridging_policy_replay.mp4)

---

## Demo: world models for hunting

<p align="center">
  <img src="malmo/docs/world_model/demo_videos/highlights/successful_hunts_2x2.gif"
       width="480" alt="Four successful hunts, shown together">
</p>

Four successful hunts from one greedy evaluation run, played at the same time.
Each quadrant is the agent's own camera, which is also what the world model
receives. The labels give the step count and the episode reward.

The agent fits a recurrent latent world model to frozen DINOv2 features, then
trains its actor and critic on rollouts imagined inside that model. Imagined
steps cost GPU time instead of game time. That matters here, because Malmo
holds every control step for about 0.15 s, so real experience is the scarce
resource.

Three agents ran on the same inputs, reward, demonstrations and step budget.
DreamerV1 is our own implementation of the original paper. Our agent is that
same code with four changes and a lookahead planner added, so the gap between
the two columns is the additions alone.

| Over two seeds | Ours | PPO | DreamerV1 |
|---|---|---|---|
| Flat arena, kill episodes | **63.8 %** | 64.0 % | 2.0 % |
| Four biomes, kills | **22 / 124** | 18 / 125 | 0 / 200 |
| Four biomes, pit deaths | **18** | 25 | 99 |
| Reward, final third | **+28** | -13 | -37 |

PPO starts strong and degrades. Our agent starts worse and improves, because
the world model keeps being refined from replayed data while PPO sees each
batch once.

**[Read the report (PDF)](malmo/docs/world_model/final_report/main.pdf)** —
method, results, and a policy probe that grades the actor rather than the
world model.

### The four benchmark biomes

<p align="center">
  <img src="malmo/docs/world_model/demo_videos/highlights/biomes_2x2.gif"
       width="480" alt="The agent moving through tundra, plains, desert and meadow">
</p>

The second stage replaces the arena with four natural worlds: tundra, plains,
desert and meadow. Terrain and foliage hide the cows, and the ground holds
sinkholes and lava. These clips run at 3x speed. The meadow panel ends in a
pit, which is how a large share of benchmark episodes end for every agent.

### How the agent works

<p align="center">
  <img src="malmo/docs/world_model/figures/architecture.png"
       width="760" alt="Agent architecture">
</p>

The camera frame passes through a frozen DINOv2 encoder. Those features plus
11 body sensors form a 6,539-number observation. A Recurrent State-Space Model
turns that into a latent state and predicts the next state and reward. The
actor and critic read the latent state, and a lookahead planner picks the
action that is actually played. Both agents start from the same warm start:
500 updates of behavioural cloning on 60 recorded demonstrations.

<p align="center">
  <img src="malmo/docs/world_model/figures/lookahead_planner.png"
       width="760" alt="The lookahead planner">
</p>

The planner is our addition. The actor proposes a few candidate actions. The
world model imagines several futures for each one. Each future is scored by
predicted reward plus the critic's value, and the best average wins.

### More clips

| Clip | Length | What it shows |
|---|---|---|
| [successful_hunts_2x2.mp4](malmo/docs/world_model/demo_videos/highlights/successful_hunts_2x2.mp4) | 27 s | the four hunts above, at full resolution |
| [biomes_2x2.mp4](malmo/docs/world_model/demo_videos/highlights/biomes_2x2.mp4) | 14 s | the four biomes above, at full resolution |
| [biome_navigation.mp4](malmo/docs/world_model/demo_videos/highlights/biome_navigation.mp4) | 129 s | one biome episode end to end, at normal speed |
| [hunt_01_kill_181steps.mp4](malmo/docs/world_model/demo_videos/highlights/hunt_01_kill_181steps.mp4) | 26 s | one hunt in full, reward +147 |
| [hunt_02_kill_142steps.mp4](malmo/docs/world_model/demo_videos/highlights/hunt_02_kill_142steps.mp4) | 20 s | the fastest kill recorded |

See [demo_videos/README.md](malmo/docs/world_model/demo_videos/README.md) for how
to record your own.

---


**Demo site** (parkour, bridging, world models): from the repo root, `python -m http.server 3456` then open [http://localhost:3456/site/](http://localhost:3456/site/).

**Live split-screen** (Minecraft camera | world-model predictions): `train.py ... --viz-port 8765` or `python malmo/rl/visualization/live_split.py --env hunting --checkpoint <ckpt>`, then open http://localhost:8765/. See `malmo/docs/world_model/report.md` §8.

**First time setup?** See [Setup & Installation](./malmo/docs/framework/setup.md) before continuing (Linux: [setup_linux.md](./malmo/docs/framework/setup_linux.md)).

> **Windows vs Linux commands:** examples below use Windows syntax (`.\Malmo\...`, `.\launchClient.bat`). On Linux, use lowercase forward-slash paths and the `.sh` launcher: `cd malmo/Minecraft && ./launchClient.sh`, and run python as `python malmo/rl/...`.

## Documentation

### Framework

- [Setup & Installation](./malmo/docs/framework/setup.md) — conda environments, Malmo installation, env vars
- [Observation Vector](./malmo/docs/framework/observation_vector.md) — what the agent perceives on each step
- [Action Space](./malmo/docs/framework/action_space.md) — available actions and how to modify them
- [Behavioral Cloning](./malmo/docs/framework/behavioral_cloning.md) — demo recording, replay, BC + PPO pipeline
- [Curriculum Training](./malmo/docs/framework/curriculum_training.md) — multi-env training with sequential, weighted, or adaptive progression
- [New Environments](./malmo/docs/framework/new_environment.md) — how to add a new Malmo environment
- [New RL Algorithms](./malmo/docs/framework/new_algorithm.md) — how to add a new training algorithm
- [New Model Architectures](./malmo/docs/framework/new_model.md) — how to swap in a different network

### Parkour

- [Parkour Guide](./malmo/docs/parkour/report.md) — world layout, observation space, action space, reward shaping, training pipeline

### Bridging

- [Bridging Guide](./malmo/docs/bridging/bridging.md) — world layout, observation space, action space, reward shaping, training pipeline

### World models

- [Uncertainty-aware imagination](./malmo/docs/world_model/report.md) — Dreamer on hunting, ensemble aleatoric/epistemic split


## Extending the Framework to Custom Tasks

| What to add | Guide |
|-------------|-------|
| New task / environment | [New Environments](./malmo/docs/framework/new_environment.md) — XML + config for new parkour variants; full env class for new task types |
| New RL algorithm | [New Algorithms](./malmo/docs/framework/new_algorithm.md) — inherit from `BaseAgent`, implement 4 methods |
| New model architecture | [New Models](./malmo/docs/framework/new_model.md) — implement 3 interface methods, swap in one import line |

---

## Quick Start — Bridging Agent

The bridging agent (crossing a 5-block gap by placing blocks) has a pre-trained baseline checkpoint, making it the fastest way to get started.

### 1. Launch Minecraft + Env Server

```powershell
# Terminal 1: Minecraft client
cd .\Malmo\Minecraft && .\launchClient.bat

# Terminal 2: Environment server
conda activate malmo
python Malmo/rl/envs/env_server.py --env bridging --port 10002 --malmo-port 10000
```

Linux equivalent:

```bash
# Terminal 1
cd malmo/Minecraft && ./launchClient.sh
# Terminal 2
conda activate malmo
python malmo/rl/envs/env_server.py --env bridging --port 10002 --malmo-port 10000
```

Wait for `Waiting for training script to connect...` before continuing.

### 2. Train (from the shared baseline checkpoint)

Start from scratch with demos → BC → PPO:

```powershell
# Record demos first
python Malmo/rl/utils/record_demos.py --env bridging --port 10002

# Then train: BC pre-training on demos, then PPO fine-tuning
python Malmo/rl/training/train_sb3.py --env bridging --base-port 10002 --demo-path Malmo/demos/bridging.json
```

Start from an existing baseline checkpoint (make sure --env flag is set correctly)
```powershell
# Terminal 3
conda activate train_env
python Malmo/rl/training/train_sb3.py --env bridging --base-port 10002 --checkpoint Malmo/rl/baselines/sb3_bridging_baseline.zip
```

### 3. Evaluate

```powershell
conda activate train_env
python Malmo/rl/evaluation/evaluate.py --env bridging --checkpoint checkpoints/sb3_bridging_final.zip --episodes 50 --port 10002
```

See the [Bridging Guide](./malmo/docs/bridging/bridging.md) for full details.

---

## Built-in Environments

### Parkour

Jump across gaps of increasing difficulty. All parkour variants share the same env class — only the mission XML and config differ.

| Environment | Description |
|-------------|-------------|
| `one_block_gap` | 1-block gap, easiest |
| `simple_jump` | 2-block gap |
| `three_block_gap` | 3-block gap, hardest single jump |
| `vertical_small` | Forward + upward jump |
| `diagonal_small` | Forward + lateral jump |
| `diagonal_medium` | 3-block gap with lateral offset |
| `multi_jump_course` | 4-jump chained course |

### Bridging

Place blocks to build a bridge across an open gap. Requires inventory management and sneaking.

| Environment | Description |
|-------------|-------------|
| `bridging` | 5-block gap (main task) |
| `bridging_1block` | 1-block gap, easiest |
| `bridging_2block` | 2-block gap |
| `bridging_3block` | 3-block gap |
| `bridging_4block` | 4-block gap |

---

## Training Options

### Curriculum Training

Train across multiple environments in a single run with automatic progression:

```powershell
python Malmo/rl/training/train.py --curriculum path/to/curriculum.json --algo ppo --base-port 10002
```

See [Curriculum Training](./malmo/docs/framework/curriculum_training.md) for the JSON format.

---

## Multi-Environment Training

Run N Minecraft clients in parallel for faster data collection:

```powershell
# Two Minecraft clients
cd .\Malmo\Minecraft && .\launchClient.bat
cd .\Malmo\Minecraft && .\launchClient.bat -port 10001

# Two env servers
conda activate malmo
python Malmo/rl/envs/env_server.py --env bridging --port 10002 --malmo-port 10000
python Malmo/rl/envs/env_server.py --env bridging --port 10003 --malmo-port 10001

# Train with 2 envs
conda activate train_env
python Malmo/rl/training/train_sb3.py --env bridging --num-envs 2 --base-port 10002
```

> On Linux, replace `cd .\Malmo\Minecraft && .\launchClient.bat` with
> `cd malmo/Minecraft && ./launchClient.sh` and `Malmo/rl/...` with `malmo/rl/...`.
> `WorkflowScripts/launch_training.sh` opens all three panes in tmux.

---



