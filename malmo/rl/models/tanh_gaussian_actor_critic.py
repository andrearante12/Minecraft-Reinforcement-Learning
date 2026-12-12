"""
models/tanh_gaussian_actor_critic.py
------------------------------------
Continuous actor-critic on RSSM features for the original DreamerV1 baseline
(algos/dreamer_v1.py). Matches Hafner et al. 2020 (dreamer/models.py):

  actor:  4 x 400 ELU -> (mean, std) over `cfg.V1_ACTION_DIM` dims,
          mean = 5 tanh(x / 5), std = softplus(x + raw_init_std) + 1e-4,
          action = tanh(mean + std * eps)   (reparameterised: gradients flow
          back through the action into the world model's dynamics)
  critic: 3 x 400 ELU -> value

The three-method model contract (get_distribution / get_value /
evaluate_actions) is kept so the class is a valid framework model; Dreamer's
training loop uses sample() / mode() / value() directly.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _mlp(in_dim, hidden, n_layers, out_dim):
    layers, d = [], in_dim
    for _ in range(n_layers):
        layers += [nn.Linear(d, hidden), nn.ELU()]
        d = hidden
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class TanhGaussianActorCritic(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        feat_dim = cfg.RSSM_DETER + cfg.WM_LATENT_DIM
        self.act_dim = int(getattr(cfg, "V1_ACTION_DIM", 6))
        hidden = int(getattr(cfg, "V1_HIDDEN", 400))
        self.actor  = _mlp(feat_dim, hidden, int(getattr(cfg, "V1_ACTOR_LAYERS", 4)), 2 * self.act_dim)
        self.critic = _mlp(feat_dim, hidden, int(getattr(cfg, "V1_VALUE_LAYERS", 3)), 1)
        self.mean_scale = 5.0
        self.min_std = 1e-4
        init_std = float(getattr(cfg, "V1_INIT_STD", 5.0))
        self.raw_init_std = math.log(math.exp(init_std) - 1.0)

    # ── Dreamer interface ────────────────────────────────────────────────────
    def dist_params(self, feat):
        raw_mean, raw_std = self.actor(feat).chunk(2, dim=-1)
        mean = self.mean_scale * torch.tanh(raw_mean / self.mean_scale)
        std = F.softplus(raw_std + self.raw_init_std) + self.min_std
        return mean, std

    def sample(self, feat):
        """Reparameterised tanh-Gaussian sample in (-1, 1)^A."""
        mean, std = self.dist_params(feat)
        return torch.tanh(mean + std * torch.randn_like(mean))

    def mode(self, feat):
        mean, _ = self.dist_params(feat)
        return torch.tanh(mean)

    def value(self, feat):
        return self.critic(feat).squeeze(-1)

    def entropy(self, feat):
        """Entropy of the pre-tanh Gaussian (diagnostic only)."""
        _, std = self.dist_params(feat)
        return (0.5 + 0.5 * math.log(2 * math.pi) + std.log()).sum(-1)

    # ── Framework model contract ─────────────────────────────────────────────
    def forward(self, feat):
        mean, std = self.dist_params(feat)
        return torch.cat([mean, std], dim=-1), self.critic(feat)

    def get_distribution(self, feat):
        mean, std = self.dist_params(feat)
        return torch.distributions.Normal(mean, std)      # pre-tanh Gaussian

    def get_value(self, feat):
        return self.critic(feat)

    def evaluate_actions(self, feat, actions):
        """actions: pre-tanh samples (B, A). Returns (log_prob, entropy, value)."""
        dist = self.get_distribution(feat)
        return dist.log_prob(actions).sum(-1), dist.entropy().sum(-1), self.critic(feat).squeeze(-1)
