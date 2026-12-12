"""
models/video_world_model.py
----------------------------
Video-based world model (DreamerV1-style RSSM) — a SEPARATE architecture from
models/world_model.py, used only by algos/dreamer_video.py (--algo dreamer_video).

Where the vector WorldModel predicts the next observation directly in
observation space (no decoder, since obs are already low-dim state vectors),
this model learns a compact RECURRENT LATENT from raw frames:

    frame, vec  --[ConvEncoder, vec MLP]-->  embed
    (deter, stoch), action, embed  --[RSSM]-->  (deter', stoch')
    feat = concat(deter', stoch')  --[ConvDecoder + heads]-->  frame, vec, reward, continuation

The RSSM (Hafner et al., "Dream to Control", 2019) carries a GRU deterministic
state plus a Gaussian stochastic latent. The stochastic latent is what lets the
model represent un-actioned randomness in the world (e.g. a fleeing animal's
motion) that a purely deterministic recurrence cannot. Training fits a
posterior (uses the real frame) and a prior (predicts blind, action-only) at
every step, and pushes them together with a KL term (floored at WM_FREE_NATS
"free nats" so the posterior isn't forced to collapse onto an under-trained
prior early in training). Imagination later rolls out PRIOR-ONLY from a real
posterior start state, since the whole point is not needing real frames.

Feature input (cfg.VWM_INPUT == "features", e.g. hunting_vision): the encoder
input is a set of FROZEN pretrained tokens (models/frozen_encoder.py — DINOv2
CLS + pooled patches) instead of pixels. A small trainable FeatureEncoder
projects them; the decoder reconstructs the tokens (DINO-WM style), not pixels.
A separate thumbnail ConvDecoder reads a STOP-GRAD latent so the dream-strip /
live viewers still get images without pixel loss shaping the latent. The
default VWM_INPUT="pixels" path builds exactly the modules it always did.

This module has no coupling to models/world_model.py or models/actor_critic.py
— the two world-model architectures are independent by design so neither can
regress the other. See models/latent_actor_critic.py for the paired policy
(acts on RSSM features, NOT on flat obs — not checkpoint-compatible with
ActorCritic/PPO/DQN/BC/dreamer).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_mlp_head(in_dim, hidden_dim, out_dim):
    """Two-layer MLP ending in `out_dim` (no final activation)."""
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.ELU(),
        nn.Linear(hidden_dim, out_dim),
    )


def symlog(x):
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x):
    return torch.sign(x) * torch.expm1(torch.abs(x))


def privileged_targets(priv):
    """12-dim privileged target stream (hunting_env layout) -> aux targets
    (...,4) = [sin(bearing), cos(bearing), dist_norm, in_range] and a validity
    mask (...,) = target sensed. Training labels only; never a model input.
    (Extra trailing dims, e.g. the hazard offset, are ignored here.)"""
    h = priv[..., 7] * 3.141592653589793
    targets = torch.stack([torch.sin(h), torch.cos(h), priv[..., 6], priv[..., 9]], dim=-1)
    return targets, (priv[..., 11] > 0.5).float()


HAZARD_SCALE = 8.0


def hazard_targets(priv):
    """Hazard offset appended to the privileged stream (dims 12:15 =
    [dx, dz, is_lava] to the nearest pit / lava cell, hunting_env
    info["hazard_rel"]) -> targets (...,3) = [dx/8, dz/8, is_lava] and a validity
    mask (no hazard recorded = all-zero offset)."""
    hz = priv[..., 12:15]
    targets = torch.stack([hz[..., 0] / HAZARD_SCALE, hz[..., 1] / HAZARD_SCALE, hz[..., 2]], dim=-1)
    valid = ((hz[..., 0].abs() + hz[..., 1].abs()) > 1e-6).float()
    return targets, valid


def _stack_states(states):
    """List of L per-step state dicts (each value (B,*)) -> dict of (B,L,*)."""
    keys = states[0].keys()
    return {k: torch.stack([s[k] for s in states], dim=1) for k in keys}


class ConvEncoder(nn.Module):
    """64x64xC frame(s) -> flat embedding. Standard 4-conv DreamerV1 encoder.

    Accepts (B,C,H,W) or (B,L,C,H,W); returns (B,embed) or (B,L,embed).
    With depth=32 and a 64x64 input this yields exactly a 1024-dim embedding
    (channels 32->64->128->256, spatial 64->31->14->6->2, 256*2*2=1024).
    """

    def __init__(self, in_channels, depth):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, depth, 4, stride=2), nn.ELU(),
            nn.Conv2d(depth, depth * 2, 4, stride=2), nn.ELU(),
            nn.Conv2d(depth * 2, depth * 4, 4, stride=2), nn.ELU(),
            nn.Conv2d(depth * 4, depth * 8, 4, stride=2), nn.ELU(),
        )

    def forward(self, x):
        squeeze_l = (x.dim() == 4)
        if squeeze_l:
            x = x.unsqueeze(1)
        B, L, C, H, W = x.shape
        x = self.net(x.reshape(B * L, C, H, W))
        x = x.reshape(B, L, -1)
        return x.squeeze(1) if squeeze_l else x


class ConvDecoder(nn.Module):
    """RSSM feature -> reconstructed 64x64xC frame. Mirrors ConvEncoder.

    Accepts (B,feat) or (B,L,feat); returns (B,C,H,W) or (B,L,C,H,W) — a raw
    pixel-space mean (no final activation; trained with MSE against frames
    normalized to roughly [-0.5, 0.5]).

    The deconv stack is the fixed DreamerV1 64x64 decoder. When `upsample_to`
    is set above 64, a bilinear upsample plus two refine convs sharpen the
    64x64 output to the requested size (extra capacity, not just stretched
    pixels) — kept as a separate optional stage so existing 64x64 checkpoints
    (upsample_to=None) load unchanged.
    """

    def __init__(self, feat_dim, out_channels, depth, embed_dim, upsample_to=None):
        super().__init__()
        self.embed_dim = embed_dim
        self.fc = nn.Linear(feat_dim, embed_dim)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, depth * 4, 5, stride=2), nn.ELU(),
            nn.ConvTranspose2d(depth * 4, depth * 2, 5, stride=2), nn.ELU(),
            nn.ConvTranspose2d(depth * 2, depth, 6, stride=2), nn.ELU(),
            nn.ConvTranspose2d(depth, out_channels, 6, stride=2),
        )
        self.refine = None
        if upsample_to and upsample_to != 64:
            self.refine = nn.Sequential(
                nn.Upsample(size=(upsample_to, upsample_to), mode="bilinear", align_corners=False),
                nn.Conv2d(out_channels, depth, 3, padding=1), nn.ELU(),
                nn.Conv2d(depth, out_channels, 3, padding=1),
            )

    def forward(self, feat):
        squeeze_l = (feat.dim() == 2)
        if squeeze_l:
            feat = feat.unsqueeze(1)
        B, L, D = feat.shape
        x = self.fc(feat.reshape(B * L, D)).reshape(B * L, self.embed_dim, 1, 1)
        x = self.net(x)
        if self.refine is not None:
            x = self.refine(x)
        _, C, H, W = x.shape
        x = x.reshape(B, L, C, H, W)
        return x.squeeze(1) if squeeze_l else x


class FeatureEncoder(nn.Module):
    """Frozen-encoder tokens (...,T,D) -> flat embedding (...,embed_dim).

    Per-token projection (shared across tokens) keeps the parameter count small
    before the flatten; token order (CLS, then row-major pooled patches) carries
    the spatial layout.
    """

    def __init__(self, n_tokens, token_dim, token_proj, embed_dim):
        super().__init__()
        self.token = nn.Sequential(
            nn.Linear(token_dim, token_proj), nn.LayerNorm(token_proj), nn.ELU())
        self.out = nn.Sequential(
            nn.Linear(n_tokens * token_proj, embed_dim), nn.LayerNorm(embed_dim), nn.ELU())

    def forward(self, tokens):
        h = self.token(tokens.float())
        return self.out(h.reshape(h.shape[:-2] + (-1,)))


class FeatureDecoder(nn.Module):
    """RSSM feature (...,feat) -> reconstructed tokens (...,T,D)."""

    def __init__(self, feat_dim, n_tokens, token_dim, hidden_dim):
        super().__init__()
        self.n_tokens, self.token_dim = n_tokens, token_dim
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ELU(),
            nn.Linear(hidden_dim, n_tokens * token_dim),
        )

    def forward(self, feat):
        out = self.net(feat)
        return out.reshape(out.shape[:-1] + (self.n_tokens, self.token_dim))


class RSSM(nn.Module):
    """Recurrent State-Space Model: GRU deterministic state + Gaussian stochastic latent.

    State dict keys: "deter" (B,deter_dim), "stoch" (B,stoch_dim),
    "mean"/"std" (B,stoch_dim) — the Gaussian the stoch sample was drawn from
    (needed for the KL loss; prior and posterior each carry their own).
    """

    def __init__(self, embed_dim, n_actions, deter_dim, stoch_dim, hidden_dim):
        super().__init__()
        self.deter_dim = deter_dim
        self.stoch_dim = stoch_dim
        self.n_actions = n_actions

        self.pre_gru = nn.Sequential(
            nn.Linear(stoch_dim + n_actions, hidden_dim), nn.ELU(),
        )
        self.gru = nn.GRUCell(hidden_dim, deter_dim)
        self.prior_net = nn.Sequential(
            nn.Linear(deter_dim, hidden_dim), nn.ELU(),
            nn.Linear(hidden_dim, 2 * stoch_dim),
        )
        self.post_net = nn.Sequential(
            nn.Linear(deter_dim + embed_dim, hidden_dim), nn.ELU(),
            nn.Linear(hidden_dim, 2 * stoch_dim),
        )

    def initial(self, batch, device):
        return {
            "deter": torch.zeros(batch, self.deter_dim, device=device),
            "stoch": torch.zeros(batch, self.stoch_dim, device=device),
            "mean":  torch.zeros(batch, self.stoch_dim, device=device),
            "std":   torch.ones(batch, self.stoch_dim, device=device),
        }

    def _sample(self, stats):
        mean, std_raw = stats.chunk(2, dim=-1)
        std = F.softplus(std_raw) + 0.1
        stoch = mean + std * torch.randn_like(mean)
        return mean, std, stoch

    def img_step(self, prev_state, prev_action):
        """Prior transition: blind to the current frame, action-conditioned only."""
        x = self.pre_gru(torch.cat([prev_state["stoch"], prev_action], dim=-1))
        deter = self.gru(x, prev_state["deter"])
        mean, std, stoch = self._sample(self.prior_net(deter))
        return {"deter": deter, "stoch": stoch, "mean": mean, "std": std}

    def obs_step(self, prev_state, prev_action, embed):
        """Posterior transition: prior + the current frame/vec embedding."""
        prior = self.img_step(prev_state, prev_action)
        mean, std, stoch = self._sample(self.post_net(torch.cat([prior["deter"], embed], dim=-1)))
        post = {"deter": prior["deter"], "stoch": stoch, "mean": mean, "std": std}
        return post, prior

    def observe(self, embeds, actions):
        """Posterior/prior over a full sequence.

        embeds:  (B,L,E) — encoder output per step.
        actions: (B,L,A) one-hot — the action taken to REACH each step (i.e.
                 already shifted by the caller; action at t=0 is all-zero).
        Each sampled window is treated as starting from the RSSM's zero
        initial state (matches DreamerV1's chunked-training convention);
        SequenceReplayBuffer guarantees a window never crosses an episode
        boundary, so this never straddles a real episode reset mid-window.
        Returns (posts, priors), each a dict of (B,L,*) tensors.
        """
        B, L, _ = embeds.shape
        state = self.initial(B, embeds.device)
        posts, priors = [], []
        for t in range(L):
            post, prior = self.obs_step(state, actions[:, t], embeds[:, t])
            posts.append(post)
            priors.append(prior)
            state = post
        return _stack_states(posts), _stack_states(priors)

    @staticmethod
    def get_feat(state):
        return torch.cat([state["stoch"], state["deter"]], dim=-1)

    def kl_loss(self, post, prior, balance=None):
        """KL(post || prior), summed over the stochastic dims -> (B,L) (or (B,) for single-step states).
        balance (DreamerV2 KL balancing, e.g. 0.8): the prior gets `balance` of
        the gradient (posterior detached) and the posterior 1 - balance (prior
        detached), so the dream is pulled toward what the encoder sees more than
        the encoder is pulled toward the dream. Value is the plain KL either way."""
        post_dist  = torch.distributions.Normal(post["mean"], post["std"])
        prior_dist = torch.distributions.Normal(prior["mean"], prior["std"])
        if balance is None:
            return torch.distributions.kl_divergence(post_dist, prior_dist).sum(-1)
        post_sg  = torch.distributions.Normal(post["mean"].detach(), post["std"].detach())
        prior_sg = torch.distributions.Normal(prior["mean"].detach(), prior["std"].detach())
        kl_prior = torch.distributions.kl_divergence(post_sg, prior_dist).sum(-1)
        kl_post  = torch.distributions.kl_divergence(post_dist, prior_sg).sum(-1)
        return balance * kl_prior + (1.0 - balance) * kl_post


class VideoWorldModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.n_actions  = cfg.N_ACTIONS
        self.deter_dim  = cfg.RSSM_DETER
        self.stoch_dim  = cfg.WM_LATENT_DIM
        self.free_nats  = getattr(cfg, "WM_FREE_NATS", 1.0)
        self.kl_scale   = getattr(cfg, "WM_KL_SCALE", 1.0)
        self.vec_size   = cfg.INPUT_SIZE

        depth = cfg.VWM_CNN_DEPTH
        self.input_kind = getattr(cfg, "VWM_INPUT", "pixels")
        feat_dim = self.deter_dim + self.stoch_dim
        if self.input_kind == "features":
            from models.frozen_encoder import token_shape
            n_tokens, token_dim = token_shape(cfg)
            self.encoder = FeatureEncoder(n_tokens, token_dim, cfg.VIS_TOKEN_PROJ, cfg.RSSM_EMBED)
            self.feat_decoder  = FeatureDecoder(feat_dim, n_tokens, token_dim, cfg.VWM_FEAT_DEC_HIDDEN)
            self.thumb_decoder = ConvDecoder(feat_dim, cfg.VIDEO_CHANNELS, depth, cfg.RSSM_EMBED,
                                              upsample_to=getattr(cfg, "VIS_THUMB", 64))
        elif self.input_kind == "pixels":
            self.encoder = ConvEncoder(cfg.VIDEO_CHANNELS, depth)
        else:
            raise ValueError("VWM_INPUT must be 'pixels' or 'features', got {0!r}".format(self.input_kind))
        self.vec_encoder = nn.Sequential(
            nn.Linear(self.vec_size, cfg.VWM_PROPRIO_EMBED),
            nn.LayerNorm(cfg.VWM_PROPRIO_EMBED),
            nn.ELU(),
        )
        embed_dim = cfg.RSSM_EMBED + cfg.VWM_PROPRIO_EMBED
        self.rssm = RSSM(embed_dim, self.n_actions, self.deter_dim, self.stoch_dim, cfg.RSSM_HIDDEN)

        if self.input_kind == "pixels":
            self.decoder = ConvDecoder(feat_dim, cfg.VIDEO_CHANNELS, depth, cfg.RSSM_EMBED)
        self.vec_head    = _make_mlp_head(feat_dim, cfg.WM_HEAD_HIDDEN, self.vec_size)
        # Reward/continuation are conditioned on (feat, action) explicitly — same
        # convention as models/world_model.py's (obs, action) -> reward — rather
        # than implicitly via the next latent state. This keeps the training
        # target alignment exact: SequenceReplayBuffer stores reward[t] as the
        # reward for taking action[t] FROM the state observed at t, so the head
        # must see action[t] directly instead of relying on it being folded into
        # a (shifted) next state.
        # VWM_REWARD_ON_NEXT: the heads read the NEXT latent state (the prior
        # reached by img_step(post_t, a_t)) and no action one-hot, so a reward
        # cannot be predicted from the action alone; the latent has to know the
        # situation the action led to (e.g. cow in range). Imagination already
        # evaluates the heads on exactly these prior features.
        self.reward_on_next = bool(getattr(cfg, "VWM_REWARD_ON_NEXT", False))
        head_in = feat_dim if self.reward_on_next else feat_dim + self.n_actions
        # Optional reward ensemble (VWM_REWARD_ENSEMBLE = K > 1): K-1 extra,
        # independently initialised reward heads trained on the same targets.
        # They agree on familiar states and disagree away from the data, so their
        # spread measures how much the reward prediction can be trusted.
        # reward_head stays member 0, so single-head checkpoints keep loading.
        n_extra = max(0, int(getattr(cfg, "VWM_REWARD_ENSEMBLE", 1)) - 1)
        # VWM_REWARD_TWOHOT: each reward head is a categorical over symlog-spaced
        # bins (DreamerV3 two-hot regression); the rare +100 kill becomes its
        # own bin instead of a tail the MSE head shrinks toward zero.
        self.twohot = bool(getattr(cfg, "VWM_REWARD_TWOHOT", False))
        n_out = 1
        if self.twohot:
            n_bins = int(getattr(cfg, "VWM_REWARD_BINS", 61))
            self.register_buffer("reward_bins", torch.linspace(-6.0, 6.0, n_bins))   # symlog(+-200)
            n_out = n_bins
        self.reward_head = _make_mlp_head(head_in, cfg.WM_HEAD_HIDDEN, n_out)
        self.reward_extra = nn.ModuleList(
            [_make_mlp_head(head_in, cfg.WM_HEAD_HIDDEN, n_out) for _ in range(n_extra)])
        self.cont_head   = _make_mlp_head(head_in, cfg.WM_HEAD_HIDDEN, 1)
        # Latent overshooting (PlaNet/DreamerV1): open-loop priors d = 2..K steps
        # ahead are also trained to match the (detached) posterior, and the aux
        # head reads them, so what the posterior knows survives in the dream.
        self.overshoot_k = int(getattr(cfg, "VWM_OVERSHOOT_K", 0))
        self.overshoot_scale = float(getattr(cfg, "VWM_OVERSHOOT_SCALE", 1.0))
        self.overshoot_priv = bool(getattr(cfg, "VWM_OVERSHOOT_PRIV", True))
        # Token loss weighting: "mean" (per element) or "var" (each token element
        # weighted by its temporal variance within the window: what changes in
        # the camera counts, the static background does not).
        self.token_weight = str(getattr(cfg, "VWM_TOKEN_WEIGHT", "mean"))
        # Reward-loss weight for large-magnitude steps (|r| >= 20: kills, hazard deaths).
        self.kill_weight = float(getattr(cfg, "VWM_KILL_WEIGHT", 1.0))
        self.kl_balance = getattr(cfg, "WM_KL_BALANCE", None)       # DreamerV2 KL balancing (e.g. 0.8)

        # Reward head regresses symlog(r) (DreamerV3) so a rare +100 kill doesn't
        # dominate the loss; predictions are symexp'd back. Off by default.
        self.symlog_reward = getattr(cfg, "VWM_SYMLOG_REWARD", False)
        # Training-time privileged auxiliary head: forces the latent to track the
        # target (bearing/distance/in-range) — from posterior AND prior features,
        # so imagination keeps tracking it too. Labels only; inputs stay pixels.
        self.priv_aux = getattr(cfg, "VWM_PRIV_AUX", False)
        # VWM_HAZARD_AUX: the aux head also regresses the offset to the nearest
        # hazard (training labels only), so the latent has to encode where the
        # pit / lava is and imagination can see the agent walking into it.
        self.hazard_aux = self.priv_aux and bool(getattr(cfg, "VWM_HAZARD_AUX", False))
        if self.priv_aux:
            self.priv_head = _make_mlp_head(feat_dim, cfg.WM_HEAD_HIDDEN, 4 + (3 if self.hazard_aux else 0))

    # ── Encoding ─────────────────────────────────────────────────────────────
    def _embed(self, frames, vecs):
        """frames: (B,L,H,W,C) uint8 or float or (B,H,W,C); vecs matching leading dims.
        In feature mode `frames` is the token tensor (B,L,T,D) / (B,T,D)."""
        if self.input_kind == "features":
            tokens = frames.float()
            return torch.cat([self.encoder(tokens), self.vec_encoder(vecs)], dim=-1), tokens
        frames_norm = frames.float() / 255.0 - 0.5
        if frames_norm.dim() == 4:
            frames_chw = frames_norm.permute(0, 3, 1, 2)
        else:
            frames_chw = frames_norm.permute(0, 1, 4, 2, 3)
        img_embed = self.encoder(frames_chw)
        vec_embed = self.vec_encoder(vecs)
        return torch.cat([img_embed, vec_embed], dim=-1), frames_norm

    @staticmethod
    def _shift_actions(actions_onehot):
        """Action at t=0 is all-zero (nothing was taken to reach the first step)."""
        prev = torch.zeros_like(actions_onehot)
        prev[:, 1:] = actions_onehot[:, :-1]
        return prev

    def decode(self, feat):
        """RSSM feature -> (frame_mean [-0.5,0.5]-space, vec_mean). Used by the viz.
        Feature mode returns the thumbnail decoder's image (VIS_THUMB square)."""
        if self.input_kind == "features":
            return self.thumb_decoder(feat), self.vec_head(feat)
        return self.decoder(feat), self.vec_head(feat)

    def head_input(self, feat, action_onehot=None):
        """What the reward/cont heads read. VWM_REWARD_ON_NEXT: `feat` must be
        the NEXT state's feature (after img_step) and the action is ignored."""
        if self.reward_on_next:
            return feat
        return torch.cat([feat, action_onehot], dim=-1)

    def next_prior_feat(self, posts, priors, actions_onehot):
        """(B,L,feat) of the prior state each action leads to: img_step(post_t, a_t).
        That is priors[t+1] from observe() for t < L-1, plus one extra img_step
        for the last step (keeps the terminal kill reward, which has no next
        observation in the buffer)."""
        last = {k: v[:, -1] for k, v in posts.items()}
        extra = self.rssm.img_step(last, actions_onehot[:, -1])
        nxt = {k: torch.cat([priors[k][:, 1:], extra[k].unsqueeze(1)], dim=1) for k in ("stoch", "deter")}
        return self.rssm.get_feat(nxt)

    def step_reward_cont(self, state, action_onehot, pessimism=0.0, return_std=False):
        """One imagination step: (state, action) -> (reward, cont, next_state[, std]).
        Handles both head conventions, so every rollout (imagination, planner,
        viewers) uses this instead of calling predict_reward_cont + img_step."""
        nxt = self.rssm.img_step(state, action_onehot)
        feat = self.rssm.get_feat(nxt) if self.reward_on_next else self.rssm.get_feat(state)
        out = self.predict_reward_cont(feat, action_onehot, pessimism=pessimism, return_std=return_std)
        return out + (nxt,)

    def predict_reward_cont(self, feat, action_onehot=None, pessimism=0.0, return_std=False):
        """(feat, action taken FROM this state) -> (reward, continuation). Used
        both by loss() and by the imagination rollout in algos/dreamer_video.py.
        With VWM_REWARD_ON_NEXT, `feat` is the next state's feature (see
        step_reward_cont) and action_onehot is ignored.

        With a reward ensemble the reward is the members' mean minus
        `pessimism` x their standard deviation (in reward units): imagined
        reward the model is unsure about is discounted, so the actor cannot
        profit from steering into states where the reward head is guessing.
        return_std=True also returns that std (zeros for a single head)."""
        feat_act = self.head_input(feat, action_onehot)
        preds = torch.stack(self._reward_outputs(feat_act))        # (K, ...)
        if self.symlog_reward or self.twohot:
            preds = symexp(preds)
        reward = preds.mean(0)
        std = preds.std(0, unbiased=False) if preds.shape[0] > 1 else torch.zeros_like(reward)
        if pessimism:
            reward = reward - pessimism * std
        cont = torch.sigmoid(self.cont_head(feat_act).squeeze(-1))
        if return_std:
            return reward, cont, std
        return reward, cont

    def _reward_outputs(self, feat_act):
        """Per-member reward in symlog space when symlog/two-hot, else raw: list of K tensors."""
        outs = []
        for h in [self.reward_head] + list(self.reward_extra):
            o = h(feat_act)
            if self.twohot:
                o = (torch.softmax(o, -1) * self.reward_bins).sum(-1)
            else:
                o = o.squeeze(-1)
            outs.append(o)
        return outs

    def _reward_loss(self, feat_act, rewards, mask):
        """Masked reward loss over all ensemble members: MSE on (symlog) reward,
        or two-hot cross-entropy; large |r| steps up-weighted by kill_weight."""
        w = mask * torch.where(rewards.abs() >= 20.0, torch.full_like(rewards, self.kill_weight), torch.ones_like(rewards))
        w_sum = w.sum().clamp_min(1e-8)
        total = 0.0
        heads = [self.reward_head] + list(self.reward_extra)
        if self.twohot:
            y = symlog(rewards).clamp(self.reward_bins[0], self.reward_bins[-1])
            n = self.reward_bins.numel()
            step = (self.reward_bins[-1] - self.reward_bins[0]) / (n - 1)
            pos = (y - self.reward_bins[0]) / step
            lo = pos.floor().long().clamp(0, n - 1); hi = (lo + 1).clamp(0, n - 1)
            w_hi = (pos - lo.float()).clamp(0, 1); w_lo = 1.0 - w_hi
            target = torch.zeros(rewards.shape + (n,), device=rewards.device)
            target.scatter_add_(-1, lo.unsqueeze(-1), w_lo.unsqueeze(-1))
            target.scatter_add_(-1, hi.unsqueeze(-1), w_hi.unsqueeze(-1))
            for h in heads:
                logp = torch.log_softmax(h(feat_act), -1)
                total = total + (-(target * logp).sum(-1) * w).sum() / w_sum
        else:
            target = symlog(rewards) if self.symlog_reward else rewards
            for h in heads:
                total = total + (((h(feat_act).squeeze(-1) - target) ** 2) * w).sum() / w_sum
        return total / len(heads)

    def _overshoot_loss(self, posts, priors, prev_actions, mask, targets=None, sensed=None):
        """Open-loop priors d = 2..K steps ahead: KL(post_t.detach() || prior_d[t])
        (free-nats clamped) plus the aux head on their features (if enabled).
        prior_d[t] for t >= d-1 is reached from prior_{d-1}[t-1] with a_{t-1}."""
        L = mask.shape[1]
        state = {k: priors[k] for k in ("deter", "stoch", "mean", "std")}   # d=1, aligned to t=0..L-1
        post_d = {k: v.detach() for k, v in posts.items()}
        l_kl, l_priv, n = 0.0, 0.0, 0
        for d in range(2, self.overshoot_k + 1):
            if L - (d - 1) < 1:
                break
            prev = {k: v[:, :-1] for k, v in state.items()}                # predicts t = d-2 .. L-2
            B, T = prev["deter"].shape[:2]
            flat = {k: v.reshape(B * T, -1) for k, v in prev.items()}
            act = prev_actions[:, d - 1:].reshape(B * T, -1)               # a_{t-1} for t = d-1 .. L-1
            nxt = self.rssm.img_step(flat, act)
            state = {k: v.reshape(B, T, -1) for k, v in nxt.items()}       # predicts t = d-1 .. L-1
            post_slice = {k: v[:, d - 1:] for k, v in post_d.items()}
            m = mask[:, d - 1:]
            kl = torch.clamp(self.rssm.kl_loss(post_slice, state), min=self.free_nats)   # post already detached
            l_kl = l_kl + (kl * m).sum() / m.sum().clamp_min(1e-8)
            if self.overshoot_priv and self.priv_aux and targets is not None:
                w = m * sensed[:, d - 1:]
                feat = self.rssm.get_feat(state)
                l_priv = l_priv + (((self.priv_head(feat)[..., :4] - targets[:, d - 1:]) ** 2).sum(-1) * w).sum() / w.sum().clamp_min(1e-8)
            n += 1
        if n == 0:
            z = torch.zeros((), device=mask.device)
            return z, z
        return l_kl / n, l_priv / n

    @torch.no_grad()
    def encode_step(self, state, prev_action_onehot, frame, vec):
        """Online single-step posterior update for acting (no sequence dim)."""
        embed, _ = self._embed(frame, vec)
        post, _ = self.rssm.obs_step(state, prev_action_onehot, embed)
        return post

    def _head_input_seq(self, feat, posts, priors, actions_onehot):
        """Sequence version of head_input for loss(): (B,L,head_in)."""
        if self.reward_on_next:
            return self.next_prior_feat(posts, priors, actions_onehot)
        return torch.cat([feat, actions_onehot], dim=-1)   # unshifted: action taken FROM this state

    # ── Training loss on a batch of real (masked) sequences ────────────────────
    def loss(self, frames, vecs, actions, rewards, dones, mask, thumbs=None, priv=None):
        """
        frames: (B,L,H,W,C) uint8   vecs: (B,L,D) f32   actions: (B,L) int64
        rewards/dones/mask: (B,L) f32 — mask=1 for real steps, 0 for padding.
        Feature mode: frames is (B,L,T,D) tokens; thumbs (B,L,h,w,C) uint8 optional;
        priv (B,L,12) privileged target stream for the auxiliary head (VWM_PRIV_AUX).
        Returns (total, metrics_dict, posts) — posts is DETACHED (safe to reuse
        as imagination start states after backward()).
        """
        eps = 1e-8
        actions_onehot = F.one_hot(actions, self.n_actions).float()
        prev_actions = self._shift_actions(actions_onehot)

        embed, frames_norm = self._embed(frames, vecs)
        posts, priors = self.rssm.observe(embed, prev_actions)
        feat = self.rssm.get_feat(posts)                      # (B,L,feat_dim)

        if self.input_kind == "features":
            return self._feature_loss(feat, posts, priors, frames_norm, vecs, actions_onehot,
                                      rewards, dones, mask, thumbs, priv)

        recon_frame, recon_vec = self.decode(feat)
        feat_act = self._head_input_seq(feat, posts, priors, actions_onehot)
        reward_pred = self.reward_head(feat_act).squeeze(-1)
        cont_logit  = self.cont_head(feat_act).squeeze(-1)

        frames_chw = frames_norm.permute(0, 1, 4, 2, 3)
        mask_sum = mask.sum().clamp_min(eps)

        n_pix = frames_chw.shape[2] * frames_chw.shape[3] * frames_chw.shape[4]
        l_image = (((recon_frame - frames_chw) ** 2).sum(dim=(2, 3, 4)) * mask).sum() / (mask_sum * n_pix)
        l_vec   = (((recon_vec - vecs) ** 2).sum(dim=-1) * mask).sum() / (mask_sum * self.vec_size)
        l_reward = (((reward_pred - rewards) ** 2) * mask).sum() / mask_sum
        cont_target = 1.0 - dones
        l_cont = (F.binary_cross_entropy_with_logits(cont_logit, cont_target, reduction="none") * mask).sum() / mask_sum

        kl_raw = self.rssm.kl_loss(posts, priors)              # (B,L)
        l_kl = (torch.clamp(kl_raw, min=self.free_nats) * mask).sum() / mask_sum

        total = (
            self.cfg.VWM_W_IMAGE   * l_image
            + self.cfg.VWM_W_PROPRIO * l_vec
            + self.cfg.VWM_W_REWARD  * l_reward
            + self.cfg.VWM_W_CONT    * l_cont
            + self.kl_scale          * l_kl
        )
        metrics = {
            "vwm_loss":    total.item(),
            "vwm_image":   l_image.item(),
            "vwm_proprio": l_vec.item(),
            "vwm_reward":  l_reward.item(),
            "vwm_cont":    l_cont.item(),
            "vwm_kl":      l_kl.item(),
        }
        posts_detached = {k: v.detach() for k, v in posts.items()}
        return total, metrics, posts_detached

    def _feature_loss(self, feat, posts, priors, tokens, vecs, actions_onehot,
                      rewards, dones, mask, thumbs, priv=None):
        eps = 1e-8
        mask_sum = mask.sum().clamp_min(eps)
        feat_act = self._head_input_seq(feat, posts, priors, actions_onehot)
        cont_logit  = self.cont_head(feat_act).squeeze(-1)

        sq = (self.feat_decoder(feat) - tokens) ** 2
        if self.token_weight == "var":
            m4 = mask[:, :, None, None]
            n_t = m4.sum(1, keepdim=True).clamp_min(1.0)
            mu = (tokens * m4).sum(1, keepdim=True) / n_t
            var = (((tokens - mu) ** 2) * m4).sum(1, keepdim=True) / n_t          # (B,1,T,D)
            w = var + 0.1 * var.mean(dim=(-1, -2), keepdim=True)
            w = w / w.mean(dim=(-1, -2), keepdim=True).clamp_min(1e-8)
            sq = sq * w
        l_feat = (sq.mean(dim=(-1, -2)) * mask).sum() / mask_sum
        l_vec  = (((self.vec_head(feat) - vecs) ** 2).sum(dim=-1) * mask).sum() / (mask_sum * self.vec_size)
        l_reward = self._reward_loss(feat_act, rewards, mask)
        l_cont = (F.binary_cross_entropy_with_logits(cont_logit, 1.0 - dones, reduction="none")
                  * mask).sum() / mask_sum
        l_kl = (torch.clamp(self.rssm.kl_loss(posts, priors, balance=self.kl_balance), min=self.free_nats)
                * mask).sum() / mask_sum

        # Thumbnail decoder: visualisation only — the stop-grad keeps pixel
        # reconstruction from shaping the latent the policy acts on.
        l_thumb = torch.zeros((), device=feat.device)
        if thumbs is not None:
            target = (thumbs.float() / 255.0 - 0.5).permute(0, 1, 4, 2, 3)
            recon = self.thumb_decoder(feat.detach())
            n_pix = target.shape[2] * target.shape[3] * target.shape[4]
            l_thumb = (((recon - target) ** 2).sum(dim=(2, 3, 4)) * mask).sum() / (mask_sum * n_pix)

        l_priv = torch.zeros((), device=feat.device)
        l_haz = torch.zeros((), device=feat.device)
        targets = sensed = None
        if self.priv_aux and priv is not None:
            targets, sensed = privileged_targets(priv.float())
            w = mask * sensed
            w_sum = w.sum().clamp_min(eps)
            prior_feat = self.rssm.get_feat(priors)
            hz_t = hz_w = None
            if self.hazard_aux and priv.shape[-1] >= 15:
                hz_t, hz_valid = hazard_targets(priv.float())
                hz_w = mask * hz_valid
            for f in (feat, prior_feat):
                out = self.priv_head(f)
                l_priv = l_priv + (((out[..., :4] - targets) ** 2).sum(-1) * w).sum() / w_sum
                if hz_t is not None:
                    l_haz = l_haz + (((out[..., 4:7] - hz_t) ** 2).sum(-1) * hz_w).sum() / hz_w.sum().clamp_min(eps)
            l_priv = 0.5 * l_priv
            l_haz = 0.5 * l_haz

        l_os_kl = l_os_priv = torch.zeros((), device=feat.device)
        if self.overshoot_k >= 2:
            l_os_kl, l_os_priv = self._overshoot_loss(posts, priors, self._shift_actions(actions_onehot),
                                                      mask, targets, sensed)

        total = (
            self.kl_scale * self.overshoot_scale * l_os_kl
            + getattr(self.cfg, "VWM_W_PRIV", 1.0) * self.overshoot_scale * l_os_priv
            + 
            self.cfg.VWM_W_IMAGE   * l_feat
            + self.cfg.VWM_W_PROPRIO * l_vec
            + self.cfg.VWM_W_REWARD  * l_reward
            + self.cfg.VWM_W_CONT    * l_cont
            + self.kl_scale          * l_kl
            + getattr(self.cfg, "VWM_W_THUMB", 1.0) * l_thumb
            + getattr(self.cfg, "VWM_W_PRIV", 1.0) * (l_priv + getattr(self.cfg, "VWM_W_HAZARD", 1.0) * l_haz)
        )
        metrics = {
            "vwm_loss":    total.item(),
            "vwm_feat":    l_feat.item(),
            "vwm_thumb":   l_thumb.item(),
            "vwm_priv":    l_priv.item(),
            "vwm_haz":     l_haz.item(),
            "vwm_proprio": l_vec.item(),
            "vwm_reward":  l_reward.item(),
            "vwm_cont":    l_cont.item(),
            "vwm_kl":      l_kl.item(),
            "vwm_os_kl":   l_os_kl.item(),
            "vwm_os_priv": l_os_priv.item(),
        }
        posts_detached = {k: v.detach() for k, v in posts.items()}
        return total, metrics, posts_detached
