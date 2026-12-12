"""
evaluation/wm_scorecard.py -- offline scorecard for the vision world model.

Extends latent_probe.py from "can the posterior read the cow" to "how good is
the model as a simulator": every metric is computed from OPEN-LOOP dreams of
k = 1, 4, 8, 15 steps (prior rollouts with the real actions, no frames) on
held-out episodes, split by data tag (flat arena, biomes, hazard walks, noisy
teacher, random policy, forest ...). Needs no Malmo: demo directories only
(utils/demo_io.py, cached DINOv2 tokens + privileged labels).

Per tag and dream length k:
  cow readout      ridge R2 (sin/cos bearing, dist, in_range) from the dreamed
                   state at t+k, fit on the training split's dreamed states
  tokens           token error of the dream at t+k relative to copying the last
                   observed tokens (ratio < 1: the dream beats "nothing moves")
                   and the posterior's own reconstruction floor
  reward           corr(predicted, real) at t+k, mean gap, kill recall
                   (real >= 50 -> predicted >= 10) and false kills,
                   corr of the k-step predicted vs real return
  end of episode   AUC of predicted P(end) vs the real terminal step, for kill
                   and hazard/fall endings separately
  actions          predicted reward after each of the 12 actions with the cow
                   in / out of range (counterfactual; the taken-action metrics
                   above are the ground-truthed ones, on noisy/random data)

    python evaluation/wm_scorecard.py --data flat=../demos/hunting_vision_L0_m3 \
        --data biomes=../demos/hunting_vision_cow_L1 --pretrain --wm-steps 3000 \
        [--cfg K=V ...] [--eval-only forest=../demos/forest_probe] [--save ckpt] [--out json]
    python evaluation/wm_scorecard.py --data ... --checkpoint checkpoints/<ckpt>.pt
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

RL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RL)
from training.configs.hunting_vision_cfg import HuntingVisionCFG
from models.video_world_model import privileged_targets
from models.latent_actor_critic import LatentActorCritic
from algos.dreamer_video import DreamerVideo
from algos.sequence_replay_buffer import SequenceReplayBuffer
from evaluation.latent_probe import ridge_r2, ACT


def safe_r2(Xtr, Ytr, Xte, Yte, alpha=10.0, min_rows=50, min_std=0.05):
    """ridge_r2 with guards: NaN per target when the held-out target barely
    varies (R2 is meaningless there) or when either split is too small."""
    out = np.full(Ytr.shape[1] if Ytr.ndim > 1 else 1, np.nan)
    if len(Xtr) < min_rows or len(Xte) < 20:
        return out
    r2 = ridge_r2(Xtr, Ytr, Xte, Yte, alpha)
    sd = Yte.std(0)
    return np.where(sd >= min_std, r2, np.nan)

HORIZONS = (1, 4, 8, 15)
HAZARD_OUTCOMES = ("stuck_in_pit", "lava", "fell")


def auc(score, label):
    """Rank AUC of score for label==1 vs 0 (no sklearn)."""
    label = np.asarray(label) > 0.5
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score)); ranks[order] = np.arange(1, len(score) + 1)
    # average ranks for ties
    s = np.asarray(score)[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return float((ranks[label].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def load_tagged(agent, spec):
    """'tag=path' -> list of episode dicts (feats, vecs, actions, rewards, dones,
    priv, outcome, tag, world_seed, hazard?). Uses the agent's demo loader so the
    DINO token cache is shared with training."""
    from utils.demo_io import load_index
    tag, path = spec.split("=", 1)
    index = load_index(path)
    entries = index["episodes"]
    outcomes = tuple(sorted(set(e.get("outcome", "unknown") for e in entries)))
    buf = agent._load_demos(path, outcomes=outcomes, assign=False)
    eps = list(buf.episodes)
    assert len(eps) == len(entries), (len(eps), len(entries))
    out = []
    for e, ent in zip(eps, entries):
        with np.load(os.path.join(path, ent["file"])) as z:
            priv = z["privileged"].astype(np.float32) if "privileged" in z else np.zeros((len(e["actions"]), 12), np.float32)
            haz = z["hazard"].astype(np.float32) if "hazard" in z else None
        ep = dict(feats=np.stack(e["feats"]), vecs=np.stack(e["vecs"]).astype(np.float32),
                  actions=np.asarray(e["actions"], np.int64), rewards=np.asarray(e["rewards"], np.float32),
                  dones=np.asarray(e["dones"], np.float32), priv=priv, hazard=haz,
                  outcome=ent.get("outcome", "unknown"), tag=tag, world_seed=ent.get("world_seed"),
                  source=ent.get("source", ""))
        out.append(ep)
    return tag, out


def build_buffer(agent, eps):
    cfg = agent.cfg
    buf = SequenceReplayBuffer(sum(len(e["actions"]) for e in eps) + 1, cfg.WM_SEQ_LEN, cfg.VWM_MIN_SEQ)
    for e in eps:
        obs = {"feats": e["feats"]}
        if agent.priv_aux:
            pv = e["priv"]
            if getattr(agent.world_model, "hazard_aux", False):
                hz = e["hazard"] if e["hazard"] is not None else np.zeros((len(e["actions"]), 3), np.float32)
                pv = np.concatenate([pv, hz], axis=1)
            obs["priv"] = pv
        buf.add_episode(obs, e["vecs"], e["actions"], e["rewards"], e["dones"])
    return buf


@torch.no_grad()
def dream_episode(agent, e, horizons, stride):
    """Open-loop dreams from every `stride`-th posterior of one episode.
    Returns per-k dicts of numpy arrays aligned on the start index."""
    wm, cfg, dev = agent.world_model, agent.cfg, agent.device
    K = max(horizons)
    f = torch.as_tensor(e["feats"], device=dev).unsqueeze(0)
    v = torch.as_tensor(e["vecs"], device=dev).unsqueeze(0)
    a = torch.as_tensor(e["actions"], device=dev)
    oh = F.one_hot(a, cfg.N_ACTIONS).float()
    embed, tokens = wm._embed(f, v)
    posts, priors = wm.rssm.observe(embed, wm._shift_actions(oh.unsqueeze(0)))
    N = len(a)
    post_feat = wm.rssm.get_feat(posts)[0]                              # (N,F)
    post_recon_err = ((wm.feat_decoder(post_feat) - tokens[0]) ** 2).mean((-1, -2))  # (N,)
    starts = np.arange(0, N - 1, stride)
    starts = starts[starts + 1 <= N - 1]
    if len(starts) == 0:
        return None
    st = {k: v_[0, starts].clone() for k, v_ in posts.items()}
    res = {k: {} for k in horizons}
    for step in range(1, K + 1):
        idx = starts + step                                              # target step t+k (may exceed N-1)
        valid = idx <= N - 1
        if not valid.any():
            break
        act_idx = np.minimum(idx - 1, N - 1)                            # action taken from state t+k-1
        r, c, nxt = wm.step_reward_cont(st, oh[act_idx])                 # reward for that action; next state
        st = nxt
        if step in horizons:
            feat = wm.rssm.get_feat(st)
            # reward for the action taken AT t+k (what imagination asks the head), where it exists
            nxt_idx = np.minimum(idx, N - 1)
            r_at, c_at, _ = wm.step_reward_cont(st, oh[nxt_idx])
            tok_err = ((wm.feat_decoder(feat) - tokens[0, nxt_idx]) ** 2).mean((-1, -2))
            copy_err = ((tokens[0, starts] - tokens[0, nxt_idx]) ** 2).mean((-1, -2))
            res[step] = dict(
                valid=valid, feat=feat.cpu().numpy(), t=idx,
                r_hat=r_at.cpu().numpy(), r_true=e["rewards"][nxt_idx],
                p_end=(1 - c_at).cpu().numpy(), done=e["dones"][nxt_idx],
                tok_err=tok_err.cpu().numpy(), copy_err=copy_err.cpu().numpy(),
                post_err=post_recon_err[nxt_idx].cpu().numpy(),
                priv=e["priv"][nxt_idx],
                haz=(e["hazard"][nxt_idx] if e["hazard"] is not None else np.zeros((len(nxt_idx), 3), np.float32)))
    # k-step returns: cumulative predicted vs real reward along the dream
    st = {k: v_[0, starts].clone() for k, v_ in posts.items()}
    ret_hat, ret_true = np.zeros(len(starts)), np.zeros(len(starts))
    rets = {}
    for step in range(1, K + 1):
        idx = starts + step - 1
        valid = idx <= N - 1
        act_idx = np.minimum(idx, N - 1)
        r, c, st = wm.step_reward_cont(st, oh[act_idx])
        ret_hat += np.where(valid, r.cpu().numpy(), 0.0)
        ret_true += np.where(valid, e["rewards"][act_idx], 0.0)
        if step in horizons:
            rets[step] = (ret_hat.copy(), ret_true.copy(), (starts + step - 1) <= N - 1)
    for k in horizons:
        if res[k]:
            res[k]["ret_hat"], res[k]["ret_true"], res[k]["ret_valid"] = rets[k]
    # counterfactual: predicted reward after each action from every posterior
    allr = []
    for k_ in range(cfg.N_ACTIONS):
        o = torch.zeros(N, cfg.N_ACTIONS, device=dev); o[:, k_] = 1
        allr.append(wm.step_reward_cont({k: v_[0] for k, v_ in posts.items()}, o)[0].cpu().numpy())
    res["pact"] = np.stack(allr, 1)
    res["post_feat"] = post_feat.cpu().numpy()
    return res


def collect(agent, eps, horizons, stride):
    rows = {k: [] for k in horizons}
    pact, priv_all, post_feat = [], [], []
    for e in eps:
        d = dream_episode(agent, e, horizons, stride)
        if d is None:
            continue
        for k in horizons:
            if d[k]:
                d[k]["outcome"] = np.array([e["outcome"]] * len(d[k]["t"]))
                rows[k].append(d[k])
        pact.append(d["pact"]); priv_all.append(e["priv"]); post_feat.append(d["post_feat"])
    out = {}
    for k in horizons:
        if rows[k]:
            out[k] = {key: np.concatenate([r[key] for r in rows[k]]) for key in rows[k][0]}
    out["pact"] = np.concatenate(pact) if pact else None
    out["priv"] = np.concatenate(priv_all) if priv_all else None
    out["post_feat"] = np.concatenate(post_feat) if post_feat else None
    return out


def score(agent, train_eps, test_eps, horizons, label, stride_train=8, stride_test=4):
    cfg = agent.cfg
    t0 = time.time()
    tr_all = collect(agent, train_eps, horizons, stride_train)
    train_tags = set(e["tag"] for e in train_eps)
    tr_by_tag = {t: collect(agent, [e for e in train_eps if e["tag"] == t], horizons, stride_train) for t in train_tags}
    tags = sorted(set(e["tag"] for e in test_eps))
    report = {"label": label, "tags": {}, "horizons": list(horizons)}
    print("\n=== scorecard: %s   (train %d eps / held-out %d eps; tags %s)" % (
        label, len(train_eps), len(test_eps), ",".join(tags)))
    for tag in tags + ["ALL"]:
        sub = [e for e in test_eps if tag == "ALL" or e["tag"] == tag]
        te = collect(agent, sub, horizons, stride_test)
        # the readout ridge is fit on the SAME tag's training split (pooled for
        # ALL and for eval-only tags), so a tag with a different cow-state
        # distribution is not scored against the wrong regressor
        tr = tr_by_tag.get(tag, tr_all)
        rep = {}
        # posterior readout (k=0) for reference
        Ytr, Mtr = privileged_targets(torch.as_tensor(tr["priv"])); Yte, Mte = privileged_targets(torch.as_tensor(te["priv"]))
        Ytr, Mtr, Yte, Mte = Ytr.numpy(), Mtr.numpy() > 0.5, Yte.numpy(), Mte.numpy() > 0.5
        r2_post = safe_r2(tr["post_feat"][Mtr], Ytr[Mtr], te["post_feat"][Mte], Yte[Mte])
        rep["k0"] = dict(bearing_r2=float(min(r2_post[0], r2_post[1])), dist_r2=float(r2_post[2]), in_range_r2=float(r2_post[3]))
        lines = ["  %-7s %-5s %7s %7s %7s | %7s %7s | %6s %6s %6s %6s %6s | %6s %6s" % (
            "tag", "k", "bear", "dist", "inrng", "tok/cp", "tok/po", "r_cor", "gap", "kill%", "false%", "R_cor", "AUCk", "AUCh") + " hazR2"]
        for k in horizons:
            if k not in te or k not in tr:
                continue
            T, R = te[k], tr[k]
            vm = T["valid"]
            Yt, Mt = privileged_targets(torch.as_tensor(T["priv"])); Yr, Mr = privileged_targets(torch.as_tensor(R["priv"]))
            Yt, Mt, Yr, Mr = Yt.numpy(), (Mt.numpy() > 0.5) & vm, Yr.numpy(), (Mr.numpy() > 0.5) & R["valid"]
            r2 = safe_r2(R["feat"][Mr], Yr[Mr], T["feat"][Mt], Yt[Mt])
            tok_cp = float(T["tok_err"][vm].mean() / max(T["copy_err"][vm].mean(), 1e-8))
            tok_po = float(T["tok_err"][vm].mean() / max(T["post_err"][vm].mean(), 1e-8))
            rh, rt = T["r_hat"][vm], T["r_true"][vm]
            r_cor = float(np.corrcoef(rh, rt)[0, 1]) if rt.std() > 0 and rh.std() > 0 else float("nan")
            gap = float(rh.mean() - rt.mean())
            kills = rt >= 50
            kill_rec = float((rh[kills] >= 10).mean()) if kills.sum() else float("nan")
            false_k = float((rh[~kills] >= 10).mean()) if (~kills).sum() else float("nan")
            rv = T["ret_valid"]
            R_cor = (float(np.corrcoef(T["ret_hat"][rv], T["ret_true"][rv])[0, 1])
                     if rv.sum() > 2 and T["ret_true"][rv].std() > 0 and T["ret_hat"][rv].std() > 0 else float("nan"))
            oc = T["outcome"]
            is_kill = np.isin(oc, ["killed"]); is_haz = np.isin(oc, HAZARD_OUTCOMES)
            auc_k = auc(T["p_end"][vm & is_kill], T["done"][vm & is_kill]) if (vm & is_kill).sum() else float("nan")
            auc_h = auc(T["p_end"][vm & is_haz], T["done"][vm & is_haz]) if (vm & is_haz).sum() else float("nan")
            # hazard readout: ridge from the dreamed state to the nearest-hazard offset (dx, dz), rows with a hazard recorded
            hv_t = vm & (np.abs(T["haz"][:, :2]).sum(1) > 1e-6); hv_r = R["valid"] & (np.abs(R["haz"][:, :2]).sum(1) > 1e-6)
            haz_r2 = safe_r2(R["feat"][hv_r], R["haz"][hv_r][:, :2], T["feat"][hv_t], T["haz"][hv_t][:, :2], min_std=0.5) if hv_t.sum() > 20 else np.full(2, np.nan)
            haz_r2 = float(np.nanmean(haz_r2)) if np.isfinite(haz_r2).any() else float("nan")
            rep["k%d" % k] = dict(bearing_r2=float(min(r2[0], r2[1])), dist_r2=float(r2[2]), in_range_r2=float(r2[3]),
                                  tok_vs_copy=tok_cp, tok_vs_post=tok_po, reward_corr=r_cor, reward_gap=gap,
                                  kill_recall=kill_rec, false_kill=false_k, return_corr=R_cor,
                                  auc_end_kill=auc_k, auc_end_hazard=auc_h, hazard_r2=haz_r2, n=int(vm.sum()))
            lines.append("  %-7s %-5d %7.2f %7.2f %7.2f | %7.2f %7.2f | %6.2f %+6.2f %6.0f %6.1f %6.2f | %6.2f %6.2f" % (
                tag, k, rep["k%d" % k]["bearing_r2"], rep["k%d" % k]["dist_r2"], rep["k%d" % k]["in_range_r2"],
                tok_cp, tok_po, r_cor, gap, 100 * kill_rec if kill_rec == kill_rec else float("nan"),
                100 * false_k if false_k == false_k else float("nan"), R_cor, auc_k, auc_h) + " %5.2f" % haz_r2)
        print("  --- %s: posterior readout bearing %.2f dist %.2f in_range %.2f (held-out steps %d)" % (
            tag, rep["k0"]["bearing_r2"], rep["k0"]["dist_r2"], rep["k0"]["in_range_r2"], int(Mte.sum())))
        print("\n".join(lines))
        # counterfactual reward per action, cow in / out of range
        inr = Yte[:, 3] > 0.5
        pa = te["pact"]
        rep["action_reward_in"] = [float(pa[inr, i].mean()) for i in range(cfg.N_ACTIONS)] if inr.sum() else None
        rep["action_reward_out"] = [float(pa[~inr, i].mean()) for i in range(cfg.N_ACTIONS)] if (~inr).sum() else None
        if inr.sum() and (~inr).sum():
            print("  action reward in/out of range: " + "  ".join(
                "%s %+.2f/%+.2f" % (ACT[i], pa[inr, i].mean(), pa[~inr, i].mean()) for i in range(cfg.N_ACTIONS)))
        report["tags"][tag] = rep
    print("  (%.0fs)" % (time.time() - t0))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", action="append", required=True, help="tag=demo_dir (train + held-out split)")
    ap.add_argument("--eval-only", action="append", default=[], help="tag=demo_dir never trained on")
    ap.add_argument("--heldout-only", action="append", default=[],
                    help="tag=demo_dir: split like --data but keep only the held-out part (data-coverage ablation)")
    ap.add_argument("--holdout-frac", type=float, default=0.25)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--pretrain", action="store_true")
    ap.add_argument("--wm-steps", type=int, default=3000)
    ap.add_argument("--cfg", action="append", default=[])
    ap.add_argument("--save", default=None)
    ap.add_argument("--out", default=None, help="write the report as JSON")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--horizons", default="1,4,8,15")
    a = ap.parse_args()
    from training.train import apply_cfg_overrides, apply_fair_settings
    cfg = HuntingVisionCFG
    apply_fair_settings(cfg, "dreamer_video", keep_demos=True)
    apply_cfg_overrides(cfg, a.cfg)
    cfg.DEMO_PATH = None
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    agent = DreamerVideo(LatentActorCritic(cfg), cfg)
    horizons = tuple(int(x) for x in a.horizons.split(","))
    train_eps, test_eps = [], []
    for spec in a.data:
        tag, eps = load_tagged(agent, spec)
        n_hold = max(1, int(round(len(eps) * a.holdout_frac)))
        train_eps += eps[:-n_hold]; test_eps += eps[-n_hold:]
        print("  %s: %d train / %d held-out episodes (%d steps)" % (tag, len(eps) - n_hold, n_hold, sum(len(e["actions"]) for e in eps)))
    for spec in a.heldout_only:
        tag, eps = load_tagged(agent, spec)
        n_hold = max(1, int(round(len(eps) * a.holdout_frac)))
        test_eps += eps[-n_hold:]
        print("  %s: %d held-out episodes only (not trained on)" % (tag, n_hold))
    for spec in a.eval_only:
        tag, eps = load_tagged(agent, spec)
        test_eps += eps
        print("  %s: %d eval-only episodes" % (tag, len(eps)))
    agent.demo_buffer = build_buffer(agent, train_eps)
    if a.checkpoint:
        agent.load(a.checkpoint)
        label = os.path.basename(a.checkpoint)
    elif a.pretrain:
        t0 = time.time()
        agent.pretrain_world_model(a.wm_steps, log_every=500)
        label = "pretrained %d steps (%s) %.0fs" % (a.wm_steps, " ".join(a.cfg) or "default cfg", time.time() - t0)
        if a.save:
            agent.save(a.save)
    else:
        raise SystemExit("pass --checkpoint or --pretrain")
    agent.world_model.eval()
    report = score(agent, train_eps, test_eps, horizons, label)
    report["cfg"] = a.cfg
    if a.out:
        with open(a.out, "w") as f:
            json.dump(report, f, indent=1)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
