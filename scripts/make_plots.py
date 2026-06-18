"""Generate the book's learning-curve figures with multi-seed variance bands.

A single training number (``DQN mean=66``) is exactly the unconverged, single-seed
result the deep-RL reproducibility literature warns against (Henderson et al.,
2018). This script runs every agent across several seeds and plots the seed-mean
with a +/- one-standard-deviation band.

It is built to be *resumable*: each (algorithm, seed) curve is cached to its own
.npz under a data directory, so a long run can be done in chunks and re-running
skips finished seeds. Two phases:

    # 1. generate per-seed curves (cached; re-runnable)
    python scripts/make_plots.py gen-classical  data/
    python scripts/make_plots.py gen-dqn        data/
    python scripts/make_plots.py gen-reinforce  data/
    python scripts/make_plots.py gen-a2c        data/
    python scripts/make_plots.py gen-ppo        data/

    # 2. render the PDFs the book embeds
    python scripts/make_plots.py render         data/ figures/

Everything runs on CPU.
"""
from __future__ import annotations

import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

C_PRIMARY, C_ACCENT, C_TEAL, C_AMBER = "#1F6FEB", "#7C3AED", "#0E9488", "#B7791F"
C_INK, C_GRAY = "#16202B", "#5B6770"
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": C_GRAY, "axes.labelcolor": C_INK,
    "xtick.color": C_GRAY, "ytick.color": C_GRAY,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 120,
})

SEEDS = 3
CLASSICAL_SEEDS = 5


def running_mean(x, w=15):
    x = np.asarray(x, dtype=np.float64)
    if len(x) < w or w <= 1:
        return x
    return np.convolve(x, np.ones(w) / w, mode="valid")


def _save(datadir, name, steps, returns):
    os.makedirs(datadir, exist_ok=True)
    np.savez(os.path.join(datadir, name + ".npz"),
             steps=np.asarray(steps), returns=np.asarray(returns))
    print("cached", name, flush=True)


def _exists(datadir, name):
    return os.path.exists(os.path.join(datadir, name + ".npz"))


# ----- generation (resumable, one seed at a time) -------------------------- #
def gen_classical(datadir):
    from rl_interview_lab.envs import GridWorld
    from rl_interview_lab.classical import q_learning, sarsa
    for seed in range(CLASSICAL_SEEDS):
        for algo, fn in [("q", q_learning), ("sarsa", sarsa)]:
            name = f"classical_{algo}_s{seed}"
            if _exists(datadir, name):
                continue
            _, _, r = fn(GridWorld(seed=seed), episodes=2500, seed=seed)
            sm = running_mean(r, 50)
            _save(datadir, name, np.arange(len(sm)), sm)


def _gen_episodic(datadir, prefix, make_agent, episodes):
    import torch
    for seed in range(SEEDS):
        name = f"{prefix}_s{seed}"
        if _exists(datadir, name):
            continue
        torch.manual_seed(seed); np.random.seed(seed)
        rets = make_agent(seed, episodes).train()
        sm = running_mean(rets, 15)
        cum = np.cumsum(rets)[len(rets) - len(sm):]   # CartPole: return == ep length
        _save(datadir, name, cum, sm)


def gen_dqn(datadir):
    import torch
    from rl_interview_lab.deep.dqn import DQNAgent, DQNConfig
    for seed in range(SEEDS):
        name = f"dqn_s{seed}"
        if _exists(datadir, name):
            continue
        torch.manual_seed(seed)
        rets = DQNAgent(DQNConfig(total_steps=18000, seed=seed)).train()
        sm = running_mean(rets, 10)
        cum = np.cumsum(rets)[len(rets) - len(sm):]
        _save(datadir, name, cum, sm)


def gen_reinforce(datadir):
    from rl_interview_lab.deep.reinforce import ReinforceAgent, ReinforceConfig
    _gen_episodic(datadir, "reinforce",
                  lambda s, e: ReinforceAgent(ReinforceConfig(episodes=e, seed=s)), 400)


def gen_a2c(datadir):
    from rl_interview_lab.deep.a2c import A2CAgent, A2CConfig
    _gen_episodic(datadir, "a2c",
                  lambda s, e: A2CAgent(A2CConfig(episodes=e, seed=s)), 400)


def gen_ppo(datadir):
    import torch
    from rl_interview_lab.deep.ppo import PPOAgent, PPOConfig
    for seed in range(SEEDS):
        name = f"ppo_s{seed}"
        if _exists(datadir, name):
            continue
        torch.manual_seed(seed); np.random.seed(seed)
        rets = PPOAgent(PPOConfig(total_steps=32768, seed=seed)).train()
        sm = running_mean(rets, 15)
        cum = np.cumsum(rets)[len(rets) - len(sm):]
        _save(datadir, name, cum, sm)


# ----- rendering ----------------------------------------------------------- #
def _load(datadir, prefix):
    out = []
    for f in sorted(glob.glob(os.path.join(datadir, prefix + "_s*.npz"))):
        d = np.load(f)
        out.append((d["steps"], d["returns"]))
    return out


def _band(ax, x, runs, color, label):
    M = np.vstack(runs)
    mean, std = M.mean(0), M.std(0)
    ax.plot(x, mean, color=color, lw=2.0, label=label)
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.18, lw=0)


def _align(curves, n=160):
    hi = min(c[0][-1] for c in curves)
    grid = np.linspace(0, hi, n)
    return grid, [np.interp(grid, s, r) for s, r in curves]


def render(datadir, outdir):
    os.makedirs(outdir, exist_ok=True)

    # Figure 1: classical
    q = _load(datadir, "classical_q"); s = _load(datadir, "classical_sarsa")
    if q and s:
        n = min(min(len(r) for _, r in q), min(len(r) for _, r in s))
        fig, ax = plt.subplots(figsize=(6.4, 3.4))
        _band(ax, np.arange(n), [r[:n] for _, r in q], C_PRIMARY, "Q-learning (off-policy)")
        _band(ax, np.arange(n), [r[:n] for _, r in s], C_AMBER, "SARSA (on-policy)")
        ax.set_xlabel("episode (smoothed, window=50)"); ax.set_ylabel("episode return")
        ax.set_title(f"GridWorld: Q-learning vs SARSA ({len(q)} seeds, mean $\\pm$ 1 std)")
        ax.legend(frameon=False, loc="lower right"); fig.tight_layout()
        fig.savefig(os.path.join(outdir, "fig_classical_qsarsa.pdf")); plt.close(fig)
        print("wrote fig_classical_qsarsa.pdf", flush=True)

    # Figure 2: DQN
    dqn = _load(datadir, "dqn")
    if dqn:
        grid, al = _align(dqn)
        fig, ax = plt.subplots(figsize=(6.4, 3.4))
        _band(ax, grid, al, C_PRIMARY, "DQN (Double; replay + target net)")
        ax.axhline(475, color=C_TEAL, ls="--", lw=1.2, label="CartPole-v1 'solved' (475)")
        ax.set_xlabel("environment steps"); ax.set_ylabel("episode return (smoothed)")
        ax.set_title(f"DQN on CartPole-v1 ({len(dqn)} seeds, mean $\\pm$ 1 std)")
        ax.legend(frameon=False, loc="lower right"); fig.tight_layout()
        fig.savefig(os.path.join(outdir, "fig_dqn.pdf")); plt.close(fig)
        print("wrote fig_dqn.pdf", flush=True)

    # Figure 3: policy-gradient family
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    any_pg = False
    for prefix, color, label in [
        ("reinforce", C_AMBER, "REINFORCE (+ baseline)"),
        ("a2c", C_TEAL, "A2C"),
        ("ppo", C_ACCENT, "PPO (clipped)"),
    ]:
        curves = _load(datadir, prefix)
        if not curves:
            continue
        any_pg = True
        grid, al = _align(curves)
        _band(ax, grid, al, color, f"{label} ({len(curves)} seeds)")
    if any_pg:
        ax.axhline(475, color=C_GRAY, ls="--", lw=1.0, label="CartPole-v1 'solved' (475)")
        ax.set_xlabel("environment steps"); ax.set_ylabel("episode return (smoothed)")
        ax.set_title("Policy-gradient methods on CartPole-v1 (mean $\\pm$ 1 std)")
        ax.legend(frameon=False, loc="lower right", fontsize=9); fig.tight_layout()
        fig.savefig(os.path.join(outdir, "fig_policy_gradient.pdf")); plt.close(fig)
        print("wrote fig_policy_gradient.pdf", flush=True)
    else:
        plt.close(fig)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "render"
    datadir = sys.argv[2] if len(sys.argv) > 2 else "data"
    dispatch = {
        "gen-classical": gen_classical, "gen-dqn": gen_dqn,
        "gen-reinforce": gen_reinforce, "gen-a2c": gen_a2c, "gen-ppo": gen_ppo,
    }
    if cmd in dispatch:
        dispatch[cmd](datadir)
    elif cmd == "render":
        outdir = sys.argv[3] if len(sys.argv) > 3 else "figures"
        render(datadir, outdir)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
