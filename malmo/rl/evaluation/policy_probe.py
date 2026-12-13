"""
evaluation/policy_probe.py
--------------------------
Does the policy ACT on what the latent knows?

The world-model scorecard (evaluation/wm_scorecard.py) grades the world model
as a predictor. This grades the actor as a consumer of it. On held-out demo
episodes it drives the recurrent state with the real frames and the real
actions, then asks the actor what it would choose at each step, and compares
that choice with the privileged truth about the prey:

  turn-toward rate  among steps where the actor picks turn_left/turn_right,
                    how often is it the turn that reduces |heading error|?
                    0.5 is a coin flip; the scripted teacher is the ceiling.
  approach rate     among steps where the prey is beyond attack range and
                    roughly ahead, how often does the actor move forward?
  attack-in-range   among steps with in_range = 1, how often does it attack?
  bearing R^2       ridge from the latent to sin/cos of the true bearing, so
                    perception and action are scored on the same steps.

A latent that reads the prey well while the turn-toward rate sits near 0.5 is
the signature of a policy that is not using its own representation.

    conda run -n train_env python malmo/rl/evaluation/policy_probe.py \
        --checkpoint <ckpt.pt> --demo-dir malmo/demos/hunting_vision_cow_L1 \
        [--episodes 12] [--algo dreamer_video|ppo_vision] [--cfg K=V]
"""

import argparse
import os
import sys

import numpy as np
import torch

RL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RL)

from training.configs.hunting_vision_cfg import HuntingVisionCFG
from utils import demo_io

TURN_LEFT, TURN_RIGHT = 5, 6
MOVE_FWD, SPRINT_FWD, JUMP_FWD = 0, 4, 11
ATTACK = 9
# privileged stream layout (envs/hunting_env.py)
P_DIST, P_HEADING, P_LOS, P_INRANGE, P_VISIBLE = 6, 7, 8, 9, 11


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--algo", default="dreamer_video",
                   choices=["dreamer_video", "ppo_vision"])
    p.add_argument("--demo-dir", action="append", required=True,
                   help="repeatable; the last 25%% of each dir is the held-out split")
    p.add_argument("--episodes", type=int, default=12, help="held-out episodes per dir")
    p.add_argument("--cfg", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--json", default=None, help="write the summary here")
    return p.parse_args()


def build_agent(a, cfg):
    from training.train import apply_cfg_overrides
    apply_cfg_overrides(cfg, a.cfg)
    if a.algo == "ppo_vision":
        from models.vision_actor_critic import VisionActorCritic
        from algos.ppo_vision import PPOVision
        agent = PPOVision(VisionActorCritic(cfg), cfg)
    else:
        from models.latent_actor_critic import LatentActorCritic
        from algos.dreamer_video import DreamerVideo
        agent = DreamerVideo(LatentActorCritic(cfg), cfg)
    agent.load(a.checkpoint)
    return agent


def held_out(demo_dir, n):
    index = demo_io.load_index(demo_dir)
    eps = index["episodes"]
    tail = eps[int(len(eps) * 0.75):]
    return tail[:n] if n else tail


def policy_actions(agent, algo, ep, cfg):
    """Greedy action per step, with the state driven by the REAL trajectory.

    Returns (actions, latent_features). For the recurrent agent the previous
    action fed into the state is the demonstrator's, not the actor's own, so
    the state follows the trajectory the privileged labels describe.
    """
    frames, vecs, demo_acts = ep["frames"], ep["vecs"], ep["actions"]
    acts, feats = [], []
    if algo == "ppo_vision":
        for t in range(len(frames)):
            with torch.no_grad():
                acts.append(int(agent.select_action((vecs[t], frames[t]), greedy=True)))
        return np.array(acts), None

    state = agent._initial_state()
    prev = agent._zero_action()
    for t in range(len(frames)):
        vec_t = torch.as_tensor(vecs[t], dtype=torch.float32,
                                device=agent.device).unsqueeze(0)
        with torch.no_grad():
            state = agent.world_model.encode_step(
                state, prev, agent.model_input(frames[t]), vec_t)
            action, _ = agent._act_from_state(state, greedy=True)
            feats.append(agent.world_model.rssm.get_feat(state).squeeze(0).cpu().numpy())
        acts.append(int(action))
        oh = torch.zeros(1, cfg.N_ACTIONS, device=agent.device)
        oh[0, int(demo_acts[t])] = 1.0          # the real action, not ours
        prev = oh
    return np.array(acts), np.array(feats)


def ridge_r2(X, Y, split=0.75):
    """R^2 of a ridge from latent features to Y, fit on the first `split`."""
    n = len(X)
    k = int(n * split)
    if k < 20 or n - k < 10:
        return float("nan")
    Xtr, Ytr, Xte, Yte = X[:k], Y[:k], X[k:], Y[k:]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    Xtr = np.hstack([Xtr, np.ones((len(Xtr), 1))])
    Xte = np.hstack([Xte, np.ones((len(Xte), 1))])
    lam = 10.0
    A = Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1])
    W = np.linalg.solve(A, Xtr.T @ Ytr)
    pred = Xte @ W
    ss_res = ((Yte - pred) ** 2).sum()
    ss_tot = ((Yte - Yte.mean(0)) ** 2).sum()
    return float(1.0 - ss_res / max(ss_tot, 1e-8))


def score(acts, priv, sign):
    """Counts for one episode. `sign` maps heading error onto 'cow is to the left'."""
    h = priv[:, P_HEADING] * sign
    vis = priv[:, P_VISIBLE] > 0.5
    in_rng = priv[:, P_INRANGE] > 0.5
    dist = priv[:, P_DIST]

    turns = np.isin(acts, [TURN_LEFT, TURN_RIGHT]) & vis & (np.abs(h) > 0.02)
    # h > 0 means the prey is to the LEFT, so turn_left is the correct turn.
    toward = ((acts == TURN_LEFT) & (h > 0)) | ((acts == TURN_RIGHT) & (h < 0))

    # "roughly ahead and far": moving forward is the useful choice
    ahead = vis & (~in_rng) & (np.abs(h) < 0.1) & (dist > 0.1)
    fwd = np.isin(acts, [MOVE_FWD, SPRINT_FWD, JUMP_FWD])

    # Choosing "attack" is not the same as landing one: the blow only counts
    # when the crosshair is actually on the animal (los_hit). An agent that
    # attacks in range but rarely on target has learned the decision and not
    # the aim, which is the difference between approaching a cow and killing
    # one.
    los = priv[:, P_LOS] > 0.5
    atk = acts == ATTACK

    return {
        "atk_n": int(atk.sum()), "atk_on_target": int((atk & los).sum()),
        "los_n": int(los.sum()),
        "turn_n": int(turns.sum()), "turn_toward": int((turns & toward).sum()),
        "ahead_n": int(ahead.sum()), "ahead_fwd": int((ahead & fwd).sum()),
        "inrange_n": int(in_rng.sum()), "inrange_attack": int((in_rng & (acts == ATTACK)).sum()),
        "steps": len(acts),
    }


def main():
    a = parse_args()
    cfg = HuntingVisionCFG
    agent = build_agent(a, cfg)

    totals, teacher_totals = {}, {}
    agree = {"same": 0, "n": 0}
    feats_all, bearing_all = [], []

    def add(d, s):
        for k, v in s.items():
            d[k] = d.get(k, 0) + v

    for demo_dir in a.demo_dir:
        for entry in held_out(demo_dir, a.episodes):
            ep = demo_io.load_episode(demo_dir, entry, frames=True)
            if "privileged" not in ep:
                continue
            priv = ep["privileged"]
            demo_acts = ep["actions"].astype(int)

            # Calibrate the heading sign on the teacher: it always turns toward
            # the prey, so the sign that makes ITS turn-toward rate exceed 0.5
            # is the correct reading of the field.
            plus = score(demo_acts, priv, +1.0)
            minus = score(demo_acts, priv, -1.0)
            sign = 1.0 if plus["turn_toward"] >= minus["turn_toward"] else -1.0
            add(teacher_totals, score(demo_acts, priv, sign))

            acts, feats = policy_actions(agent, a.algo, ep, cfg)
            add(totals, score(acts, priv, sign))
            agree["same"] += int((acts == demo_acts).sum())
            agree["n"] += len(acts)

            if feats is not None:
                vis = priv[:, P_VISIBLE] > 0.5
                if vis.sum() > 30:
                    h = priv[vis, P_HEADING] * sign * np.pi
                    feats_all.append(feats[vis])
                    bearing_all.append(np.stack([np.sin(h), np.cos(h)], axis=-1))

    def rate(d, num, den):
        return d[num] / d[den] if d.get(den) else float("nan")

    r2 = float("nan")
    if feats_all:
        r2 = ridge_r2(np.concatenate(feats_all), np.concatenate(bearing_all))

    out = {
        "checkpoint": os.path.basename(a.checkpoint),
        "algo": a.algo,
        "steps": totals.get("steps", 0),
        "policy_turn_toward": rate(totals, "turn_toward", "turn_n"),
        "teacher_turn_toward": rate(teacher_totals, "turn_toward", "turn_n"),
        "policy_turn_share": totals.get("turn_n", 0) / max(totals.get("steps", 1), 1),
        "policy_approach": rate(totals, "ahead_fwd", "ahead_n"),
        "teacher_approach": rate(teacher_totals, "ahead_fwd", "ahead_n"),
        "policy_attack_in_range": rate(totals, "inrange_attack", "inrange_n"),
        "policy_attack_on_target": rate(totals, "atk_on_target", "atk_n"),
        "teacher_attack_on_target": rate(teacher_totals, "atk_on_target", "atk_n"),
        "policy_los_share": totals.get("los_n", 0) / max(totals.get("steps", 1), 1),
        "teacher_attack_in_range": rate(teacher_totals, "inrange_attack", "inrange_n"),
        "latent_bearing_r2": r2,
        "action_agreement": agree["same"] / max(agree["n"], 1),
        "n_turn_steps": totals.get("turn_n", 0),
        "n_ahead_steps": totals.get("ahead_n", 0),
        "n_inrange_steps": totals.get("inrange_n", 0),
    }

    print("=" * 66)
    print("Policy probe:", out["checkpoint"], "|", a.algo, "|", out["steps"], "steps")
    print("=" * 66)
    print("  latent bearing R^2 (perception)   {0:.3f}".format(out["latent_bearing_r2"]))
    print("  turn toward prey   policy {0:.3f}   teacher {1:.3f}   (n={2})".format(
        out["policy_turn_toward"], out["teacher_turn_toward"], out["n_turn_steps"]))
    print("  approach when ahead policy {0:.3f}   teacher {1:.3f}   (n={2})".format(
        out["policy_approach"], out["teacher_approach"], out["n_ahead_steps"]))
    print("  attack when in range policy {0:.3f}  teacher {1:.3f}   (n={2})".format(
        out["policy_attack_in_range"], out["teacher_attack_in_range"],
        out["n_inrange_steps"]))
    print("  attack ON TARGET   policy {0:.3f}   teacher {1:.3f}".format(
        out["policy_attack_on_target"], out["teacher_attack_on_target"]))
    print("  share of steps spent turning       {0:.3f}".format(out["policy_turn_share"]))
    print("  action agreement with demo        {0:.3f}".format(out["action_agreement"]))

    if a.json:
        import json
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        json.dump(out, open(a.json, "w"), indent=2)
        print("wrote", a.json)


if __name__ == "__main__":
    main()
