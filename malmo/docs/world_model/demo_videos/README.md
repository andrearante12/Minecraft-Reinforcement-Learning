# Demo videos

What the agent's own camera sees, recorded during greedy evaluation. These
are the frames the world model actually receives (224x224, upscaled for
viewing), not a spectator view.

## Watch these

| Clip | Length | What it shows |
|---|---|---|
| `highlights/successful_hunts_2x2.mp4` | 27 s | **Start here.** All four successful hunts at once in a 2x2 grid, each quadrant labelled with its steps and reward. Shorter hunts hold their final frame so the grid runs to the end of the longest. |
| `highlights/successful_hunts.mp4` | 96 s | The same four hunts one after another, if you would rather watch them in sequence. |
| `highlights/hunt_01_kill_181steps.mp4` | 26 s | One hunt in full, reward +147. |
| `highlights/hunt_02_kill_142steps.mp4` | 20 s | The fastest kill recorded, 142 steps. |
| `highlights/biome_navigation.mp4` | 129 s | The harder task: the agent moving through a natural biome with hazards, where cows are hidden by terrain. |

The agent in the highlight clips is the main world-model agent from the
report (`dreamer_video_..._m8haz_ep202_final.pt`), evaluated greedily on the
flat arena. It killed in **4 of 8** recorded episodes, with rewards of +139
to +147 on the successful ones.

## Raw recordings

`main_flat/`, `guided_flat/` and `guided_biome/` hold every episode recorded,
named `ep<tag>_<n>_<biome>_<outcome>_r<reward>_s<steps>.mp4`, including the
unsuccessful ones. They are kept out of git (see `.gitignore`) because they
total about 220 MB; regenerate them with the command below.

## Reproducing

```bash
# clients on a virtual display
bash malmo/rl/utils/malmo_up.sh 1 10010 /tmp/mc

# env server (conda: malmo), MALMO_HUNT_LEVEL=0 flat arena, 1 four biomes
DISPLAY=:99 MALMO_HUNT_LEVEL=0 python malmo/rl/envs/env_server.py \
    --env hunting_vision --port 9990 --malmo-port 10010

# record (conda: train_env) -- --video-dir saves one mp4 per episode
python malmo/rl/evaluation/evaluate_hunting.py --algo dreamer_video \
    --checkpoint <ckpt.pt> --episodes 8 --port 9990 \
    --video-dir malmo/docs/world_model/demo_videos/main_flat
```
