"""
tests/smoke_dreamer_v1.py -- offline smoke test for the original-DreamerV1 baseline.

    conda run -n train_env python malmo/rl/tests/smoke_dreamer_v1.py

Fake vision env (224x224 frames, 11-dim vec, continuous 6-dim actions), no
Malmo: prefill + policy collection, one update (world model + behaviour),
finite losses, checkpoint round-trip, evaluation acting, and the continuous
action path of EnvClient's step encoding.
"""
import os, sys, tempfile
import numpy as np
import torch

RL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RL)
from training.configs.hunting_vision_cfg import HuntingVisionCFG
from training.train import apply_v1_settings
from models.tanh_gaussian_actor_critic import TanhGaussianActorCritic
from algos.dreamer_v1 import DreamerV1


class FakeEnv:
    def __init__(self, seed, ep_len=40):
        self.rng = np.random.RandomState(seed); self.t = 0; self.ep_len = ep_len
    def _obs(self):
        return (self.rng.randn(11).astype(np.float32), self.rng.randint(0, 256, (224, 224, 3), dtype=np.uint8))
    def reset(self):
        self.t = 0; return self._obs()
    def step(self, action):
        a = np.asarray(action, dtype=np.float32)
        assert a.shape == (6,) and np.all(np.abs(a) <= 1.0), a
        self.t += 1
        done = self.t >= self.ep_len
        return self._obs(), float(a[0]) * 0.1 + (10.0 if done else 0.0), done, {"outcome": "timeout" if done else "alive"}


def check(name, ok):
    print("[{0}] {1}".format("OK" if ok else "FAIL", name))
    if not ok:
        raise SystemExit(1)


def main():
    cfg = HuntingVisionCFG
    apply_v1_settings(cfg)
    cfg.V1_PREFILL, cfg.V1_TRAIN_EVERY, cfg.V1_TRAIN_STEPS, cfg.V1_BATCH, cfg.V1_SEQ_LEN = 20, 10, 2, 4, 16
    agent = DreamerV1(TanhGaussianActorCritic(cfg), cfg, n_envs=2)
    envs = [FakeEnv(1), FakeEnv(2)]
    obs = [e.reset() for e in envs]
    n_updates, keys = 0, set()
    for _ in range(60):
        obs, r, d, info = agent.collect_steps(envs, obs)
        for i, dd in enumerate(d):
            if dd:
                obs[i] = envs[i].reset()
        if agent.buffer_full():
            logs = agent.update()
            n_updates += 1
            keys |= set(logs)
            check("losses finite", all(np.isfinite(v) for v in logs.values()))
    check("updates ran ({0})".format(n_updates), n_updates >= 2)
    check("logs carry wm/actor/critic keys", {"wm_loss", "wm_kl", "actor_loss", "critic_loss", "imag_return"} <= keys)
    check("buffer holds act_vec", "act_vec" in agent.buffer.obs_keys())
    tmp = tempfile.mkdtemp()
    agent.save(os.path.join(tmp, "v1.pt"))
    agent2 = DreamerV1(TanhGaussianActorCritic(cfg), cfg, n_envs=1)
    agent2.load(os.path.join(tmp, "v1.pt"))
    same = all(torch.equal(a, b) for a, b in zip(agent.world_model.state_dict().values(), agent2.world_model.state_dict().values()))
    check("checkpoint round-trip", same)
    agent2.reset_eval_state()
    acts = [agent2.select_action(envs[0]._obs(), greedy=True) for _ in range(5)]
    check("eval actions are 6-dim in [-1,1]", all(a.shape == (6,) and np.all(np.abs(a) <= 1) for a in acts))
    # EnvClient step encoding of a vector action
    from envs import env_client
    sent = {}
    class FakeClient(env_client.EnvClient):
        def __init__(self): self.video = True; self.frame_shape = (224, 224, 3); self.observation_shape = (11,)
        def _send(self, d): sent.update(d)
        def _recv(self): return {"obs": [0.0] * 11, "reward": 0.0, "done": False, "info": {}}
        def _remember_frame(self, resp): return np.zeros((224, 224, 3), np.uint8)
    FakeClient().step(np.array([0.5, -0.25, 0, 0, 1, 0]))
    check("EnvClient sends a float list for vector actions", isinstance(sent["action"], list) and len(sent["action"]) == 6)
    FakeClient().step(3)
    check("EnvClient still sends an int for discrete actions", sent["action"] == 3)
    print("ALL DREAMER V1 CHECKS PASSED")


if __name__ == "__main__":
    main()
