"""
algos/dreamer_v1.py
-------------------
The ORIGINAL DreamerV1 (Hafner, Lillicrap, Ba, Norouzi, "Dream to Control",
ICLR 2020), as published, as a baseline for our improved agent
(algos/dreamer_video.py). Everything that our agent added is absent here:

  observation     64x64 RGB pixels only (frames downscaled from the camera;
                  no proprioception, no frozen DINOv2 tokens)
  world model     conv encoder/decoder (depth 32), RSSM with 200 deterministic
                  + 30 Gaussian stochastic units, hidden 200; pixel
                  reconstruction + reward MSE + KL with free nats 3, scale 1;
                  no continuation head (fixed discount), no aux heads, no
                  reward ensemble, no symlog
  actions         continuous: [move, strafe, turn, pitch, attack, jump] in
                  [-1, 1] (hunting_env maps them to the same Malmo commands the
                  discrete presets use; attack/jump are on when > 0)
  actor           tanh-Gaussian, trained by backpropagating the imagined
                  lambda-return through the learned dynamics and reward model
                  (horizon 15, lambda 0.95, gamma 0.99), no entropy bonus
  critic          regressed to the same lambda-returns, no target network
  collection      random prefill, additive Gaussian exploration noise 0.3,
                  then 100 gradient steps every 1000 collected steps on
                  batches of 50 sequences x 50 steps
  optimisers      Adam 6e-4 (model) / 8e-5 (actor) / 8e-5 (critic),
                  eps 1e-7, gradient clip 100
  nothing else    no demonstrations, no behaviour cloning, no privileged
                  labels, no planner

The only deliberate deviations from the paper are forced by the task and are
listed in docs/world_model/results/m4_original_dreamer/README.md: action
repeat 1 (the env's 0.15 s control step already plays that role) and a
binary attack / jump dimension.

Reuses ConvEncoder / ConvDecoder / RSSM from models/video_world_model.py and
SequenceReplayBuffer; the actor-critic is models/tanh_gaussian_actor_critic.py.
Observations arrive as (vec, frame) tuples from EnvClient(video=True); the vec
is ignored. Register as "dreamer_v1" in train.py's ALGO_REGISTRY.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from algos.base_agent import BaseAgent
from algos.sequence_replay_buffer import SequenceReplayBuffer
from models.video_world_model import ConvEncoder, ConvDecoder, RSSM, _make_mlp_head


class DreamerV1(BaseAgent):
    def __init__(self, model, cfg, n_envs=1):
        self.model  = model             # TanhGaussianActorCritic
        self.cfg    = cfg
        self.n_envs = n_envs
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        self.act_dim   = int(getattr(cfg, "V1_ACTION_DIM", 6))
        self.img_size  = int(getattr(cfg, "V1_IMAGE_SIZE", 64))
        depth          = int(getattr(cfg, "V1_CNN_DEPTH", 32))
        self.deter_dim = int(cfg.RSSM_DETER)
        self.stoch_dim = int(cfg.WM_LATENT_DIM)
        feat_dim       = self.deter_dim + self.stoch_dim
        embed_dim      = depth * 8 * 2 * 2                      # 1024 at depth 32, 64x64 input

        self.encoder = ConvEncoder(3, depth)
        self.decoder = ConvDecoder(feat_dim, 3, depth, embed_dim)
        self.rssm    = RSSM(embed_dim, self.act_dim, self.deter_dim, self.stoch_dim, int(cfg.RSSM_HIDDEN))
        hidden = int(getattr(cfg, "V1_HIDDEN", 400))
        self.reward_head = nn.Sequential(
            nn.Linear(feat_dim, hidden), nn.ELU(), nn.Linear(hidden, hidden), nn.ELU(), nn.Linear(hidden, 1))
        self.world_model = nn.ModuleList([self.encoder, self.decoder, self.rssm, self.reward_head]).to(self.device)

        eps = float(getattr(cfg, "V1_ADAM_EPS", 1e-7))
        self.wm_optimizer = optim.Adam(self.world_model.parameters(), lr=float(getattr(cfg, "V1_MODEL_LR", 6e-4)), eps=eps)
        self.optimizer    = optim.Adam(self.model.actor.parameters(), lr=float(getattr(cfg, "V1_ACTOR_LR", 8e-5)), eps=eps)
        self.critic_optimizer = optim.Adam(self.model.critic.parameters(), lr=float(getattr(cfg, "V1_VALUE_LR", 8e-5)), eps=eps)
        self.grad_clip = float(getattr(cfg, "V1_GRAD_CLIP", 100.0))

        self.seq_len = int(getattr(cfg, "V1_SEQ_LEN", 50))
        self.buffer  = SequenceReplayBuffer(int(getattr(cfg, "V1_BUFFER_CAPACITY", 200000)), self.seq_len,
                                            int(getattr(cfg, "V1_MIN_SEQ", 8)))
        self.steps_done = 0
        self.prefill     = int(getattr(cfg, "V1_PREFILL", 5000))
        self.train_every = int(getattr(cfg, "V1_TRAIN_EVERY", 1000))
        self.train_steps = int(getattr(cfg, "V1_TRAIN_STEPS", 100))
        self.batch_size  = int(getattr(cfg, "V1_BATCH", 50))
        self.horizon     = int(getattr(cfg, "V1_HORIZON", 15))
        self.gamma       = float(getattr(cfg, "V1_GAMMA", 0.99))
        self.lam         = float(getattr(cfg, "V1_LAMBDA", 0.95))
        self.free_nats   = float(getattr(cfg, "V1_FREE_NATS", 3.0))
        self.kl_scale    = float(getattr(cfg, "V1_KL_SCALE", 1.0))
        self.expl_noise  = float(getattr(cfg, "V1_EXPL_NOISE", 0.3))
        self.action_repeat = int(getattr(cfg, "V1_ACTION_REPEAT", 1))
        self._real_reward_ema = 0.0

        self._env_state    = [self.rssm.initial(1, self.device) for _ in range(n_envs)]
        self._env_prev_act = [torch.zeros(1, self.act_dim, device=self.device) for _ in range(n_envs)]
        self._eval_state = None
        self._eval_prev_act = None
        self._eval_cache = None
        n_params = sum(p.numel() for p in self.world_model.parameters()) + sum(p.numel() for p in self.model.parameters())
        print("DreamerV1 (original): pixels {0}x{0}, actions {1}-dim continuous, RSSM deter={2} stoch={3}, "
              "params {4} | prefill {5}, {6} updates / {7} steps, batch {8}x{9}, horizon {10}".format(
                  self.img_size, self.act_dim, self.deter_dim, self.stoch_dim, n_params, self.prefill,
                  self.train_steps, self.train_every, self.batch_size, self.seq_len, self.horizon))

    # ── Frames ───────────────────────────────────────────────────────────────
    def _downscale(self, frames):
        """(N,H,W,3) uint8 -> (N,s,s,3) uint8 (area interpolation)."""
        x = torch.as_tensor(np.stack([np.asarray(f, dtype=np.uint8) for f in frames]), device=self.device)
        if x.shape[1] == self.img_size and x.shape[2] == self.img_size:
            return x
        x = x.permute(0, 3, 1, 2).float()
        x = F.interpolate(x, size=(self.img_size, self.img_size), mode="area")
        return x.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous()

    def _embed(self, frames_u8):
        """(...,s,s,3) uint8 -> encoder embedding; frames normalised to [-0.5, 0.5]."""
        x = frames_u8.float() / 255.0 - 0.5
        x = x.permute(0, 1, 4, 2, 3) if x.dim() == 5 else x.permute(0, 3, 1, 2)
        return self.encoder(x)

    @staticmethod
    def feat(state):
        return RSSM.get_feat(state)

    # ── Acting ───────────────────────────────────────────────────────────────
    @torch.no_grad()
    def _posterior(self, state, prev_act, frame_u8):
        embed = self._embed(frame_u8.unsqueeze(0))
        post, _ = self.rssm.obs_step(state, prev_act, embed)
        return post

    def _policy_action(self, state, explore):
        with torch.no_grad():
            a = self.model.sample(self.feat(state)) if explore else self.model.mode(self.feat(state))
            if explore and self.expl_noise > 0:
                a = (a + self.expl_noise * torch.randn_like(a)).clamp(-1.0, 1.0)
        return a

    def collect_step(self, env, obs, env_idx=0):
        nxt, r, d, info = self.collect_steps([env], [obs])
        return nxt[0], r[0], bool(d[0]), info[0]

    def collect_steps(self, envs, obs_all):
        n = len(envs)
        frames = self._downscale([o[1] for o in obs_all])
        next_obs, rewards, dones, infos = [None] * n, np.zeros(n, np.float32), np.zeros(n, np.float32), [None] * n
        for i, env in enumerate(envs):
            state = self._posterior(self._env_state[i], self._env_prev_act[i], frames[i])
            if self.steps_done < self.prefill:
                a = torch.rand(1, self.act_dim, device=self.device) * 2.0 - 1.0
            else:
                a = self._policy_action(state, explore=True)
            a_np = a[0].cpu().numpy()
            total, done, info, nxt = 0.0, False, {}, None
            for _ in range(self.action_repeat):
                nxt, r, done, info = env.step(a_np)
                total += float(r)
                if done:
                    break
            self.steps_done += 1
            self._real_reward_ema += (total - self._real_reward_ema) / 2000.0
            self.buffer.add_obs({"frames": frames[i].cpu().numpy(), "act_vec": a_np.astype(np.float32)},
                                np.zeros(1, np.float32), 0, total, done)
            if done:
                self._env_state[i] = self.rssm.initial(1, self.device)
                self._env_prev_act[i] = torch.zeros(1, self.act_dim, device=self.device)
            else:
                self._env_state[i] = state
                self._env_prev_act[i] = a
            next_obs[i], rewards[i], dones[i], infos[i] = nxt, total, float(done), info
        return next_obs, rewards, dones, infos

    def buffer_full(self):
        return (self.steps_done >= self.prefill and self.buffer.has_samples()
                and self.steps_done % self.train_every < self.n_envs)

    def reset_eval_state(self):
        self._eval_state = None
        self._eval_prev_act = None
        self._eval_cache = None

    def select_action(self, obs, greedy=False):
        """Mode action (no exploration noise) with a persistent RSSM state;
        call reset_eval_state() at episode boundaries. Returns a numpy vector."""
        if self._eval_state is None:
            self._eval_state = self.rssm.initial(1, self.device)
            self._eval_prev_act = torch.zeros(1, self.act_dim, device=self.device)
        frame = self._downscale([obs[1]])[0]
        state = self._posterior(self._eval_state, self._eval_prev_act, frame)
        a = self._policy_action(state, explore=not greedy)
        self._eval_state, self._eval_prev_act = state, a
        return a[0].cpu().numpy()

    # ── Training ─────────────────────────────────────────────────────────────
    def _world_model_step(self, batch):
        frames  = torch.as_tensor(batch["frames"], device=self.device)              # (B,L,s,s,3) uint8
        actions = torch.as_tensor(batch["act_vec"], dtype=torch.float32, device=self.device)
        rewards = torch.as_tensor(batch["rewards"], dtype=torch.float32, device=self.device)
        mask    = torch.as_tensor(batch["mask"], dtype=torch.float32, device=self.device)
        B, L = mask.shape
        prev = torch.zeros_like(actions); prev[:, 1:] = actions[:, :-1]
        embed = self._embed(frames)
        posts, priors = self.rssm.observe(embed, prev)
        feat = self.feat(posts)
        target = frames.float() / 255.0 - 0.5
        recon = self.decoder(feat)                                                   # (B,L,3,s,s)
        # Gaussian log-likelihood up to a constant: sum over pixels, mean over steps (as in the paper)
        l_image = (((recon - target.permute(0, 1, 4, 2, 3)) ** 2).sum(dim=(2, 3, 4)) * mask).sum() / mask.sum().clamp_min(1)
        # reward model: the reward that arrives WITH observation t (our buffer stores
        # reward[t] for the action taken at t, so the target is shifted by one)
        r_target = torch.zeros_like(rewards); r_target[:, 1:] = rewards[:, :-1]
        r_mask = mask.clone(); r_mask[:, 0] = 0
        r_pred = self.reward_head(feat).squeeze(-1)
        l_reward = (((r_pred - r_target) ** 2) * r_mask).sum() / r_mask.sum().clamp_min(1)
        kl = self.rssm.kl_loss(posts, priors)
        l_kl = (torch.clamp(kl, min=self.free_nats) * mask).sum() / mask.sum().clamp_min(1)
        loss = l_image + l_reward + self.kl_scale * l_kl
        self.wm_optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.world_model.parameters(), self.grad_clip)
        self.wm_optimizer.step()
        posts_d = {k: v.detach() for k, v in posts.items()}
        return dict(wm_loss=loss.item(), wm_image=l_image.item() / (3 * self.img_size * self.img_size),
                    wm_reward=l_reward.item(), wm_kl=(kl * mask).sum().item() / max(1.0, mask.sum().item())), posts_d, mask

    def _lambda_returns(self, rewards, values, discount):
        """rewards (H,B) for steps 1..H, values (H+1,B) at states 0..H, discount scalar."""
        H = rewards.shape[0]
        last = values[-1]
        out = [None] * H
        for t in reversed(range(H)):
            last = rewards[t] + discount * ((1 - self.lam) * values[t + 1] + self.lam * last)
            out[t] = last
        return torch.stack(out)                                                       # (H,B)

    def _behaviour_step(self, posts, mask):
        """Imagine from every real posterior state; actor by dynamics backprop,
        critic by regression to the detached lambda-returns."""
        flat = mask.reshape(-1) > 0.5
        state = {k: v.reshape(-1, v.shape[-1])[flat] for k, v in posts.items()}
        feats, rewards = [self.feat(state)], []
        for _ in range(self.horizon):
            a = self.model.sample(feats[-1])                        # reparameterised: grads flow to the actor
            state = self.rssm.img_step(state, a)
            f = self.feat(state)
            feats.append(f)
            rewards.append(self.reward_head(f).squeeze(-1))
        feats = torch.stack(feats)                                   # (H+1,B,F)
        rewards = torch.stack(rewards)                               # (H,B)
        values = self.model.value(feats)                             # (H+1,B), grads through features too
        returns = self._lambda_returns(rewards, values, self.gamma)  # (H,B)
        actor_loss = -returns.mean()
        self.optimizer.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.model.actor.parameters(), self.grad_clip)
        self.optimizer.step()
        # critic: value(feat_t) -> lambda-return from t, for t = 0..H-1
        v_pred = self.model.value(feats[:-1].detach())
        critic_loss = 0.5 * ((v_pred - returns.detach()) ** 2).mean()
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.model.critic.parameters(), self.grad_clip)
        self.critic_optimizer.step()
        with torch.no_grad():
            ent = self.model.entropy(feats[0]).mean().item()
        return dict(actor_loss=actor_loss.item(), critic_loss=critic_loss.item(),
                    imag_return=returns[0].mean().item(), imag_reward=rewards.mean().item(),
                    actor_entropy=ent)

    def update(self, last_obs=None):
        logs = {}
        for _ in range(self.train_steps):
            batch = self.buffer.sample_sequences(self.batch_size)
            wm_logs, posts, mask = self._world_model_step(batch)
            logs.update(wm_logs)
            logs.update(self._behaviour_step(posts, mask))
        logs["real_reward_ema"] = self._real_reward_ema
        logs["optimism_gap"] = logs.get("imag_reward", 0.0) - self._real_reward_ema
        return logs

    def set_progress(self, fraction):
        pass

    # ── Checkpointing ─────────────────────────────────────────────────────────
    def _extra_state(self):
        return {"v1_world_model_state": self.world_model.state_dict(),
                "v1_wm_optimizer_state": self.wm_optimizer.state_dict(),
                "v1_critic_optimizer_state": self.critic_optimizer.state_dict(),
                "steps_done": self.steps_done}

    def _load_extra_state(self, state):
        if "v1_world_model_state" in state:
            self.world_model.load_state_dict(state["v1_world_model_state"])
        if "v1_wm_optimizer_state" in state:
            self.wm_optimizer.load_state_dict(state["v1_wm_optimizer_state"])
        if "v1_critic_optimizer_state" in state:
            self.critic_optimizer.load_state_dict(state["v1_critic_optimizer_state"])
        self.steps_done = int(state.get("steps_done", self.steps_done))
