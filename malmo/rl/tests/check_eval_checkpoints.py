"""Offline load check for the evaluation checkpoints.

    conda run -n train_env python malmo/rl/tests/check_eval_checkpoints.py

Mimics evaluate_hunting.py's agent construction and load, with no EnvClient,
so an architecture mismatch shows up here in seconds instead of after three
Minecraft clients are already running. See
docs/world_model/final_report/REMAINING_RUNS.md for the runbook this guards.

The third case is deliberate: it shows the PPO seed-2 checkpoint failing
without the VWM_PRIV_AUX=False override it was trained with.
"""
import os
import sys

RL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RL)

from training.configs.hunting_vision_cfg import HuntingVisionCFG as cfg
from training.train import apply_cfg_overrides

CKPT = os.path.join(RL, "checkpoints")

CASES = [
    ("dreamer_video", "dreamer_video_hunting_vision_dreamer_video_50k_"
     "m6bench_s2r_ep206_final.pt", []),
    ("ppo_vision", "ppo_vision_hunting_vision_ppo_vision_50k_"
     "m3bench_s2_ep229_final.pt", ["VWM_PRIV_AUX=False"]),
    # The same PPO checkpoint without the override, to show what the flag does.
    ("ppo_vision", "ppo_vision_hunting_vision_ppo_vision_50k_"
     "m3bench_s2_ep229_final.pt", []),
]

for algo, name, overrides in CASES:
    path = os.path.join(CKPT, name)
    label = f"{algo} --cfg {' '.join(overrides) or '(none)'}"
    # Fresh view of the config for each case.
    for key, value in [("VWM_PRIV_AUX", True)]:
        setattr(cfg, key, value)
    apply_cfg_overrides(cfg, overrides)
    try:
        if algo == "ppo_vision":
            from models.vision_actor_critic import VisionActorCritic
            from algos.ppo_vision import PPOVision
            agent = PPOVision(VisionActorCritic(cfg), cfg)
        else:
            from models.latent_actor_critic import LatentActorCritic
            from algos.dreamer_video import DreamerVideo
            agent = DreamerVideo(LatentActorCritic(cfg), cfg)
        agent.load(path)
        print(f"[OK]   {label}")
    except Exception as exc:  # noqa: BLE001 - this is the point of the check
        print(f"[FAIL] {label}\n       {type(exc).__name__}: {str(exc)[:300]}")
