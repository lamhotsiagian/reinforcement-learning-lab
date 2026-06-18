"""End-to-end smoke demo for rl_interview_lab.

Runs a short version of every chapter's module so you can confirm the whole
library works on your machine in a couple of minutes on CPU.

    python scripts/demo.py            # run everything
    python scripts/demo.py classical  # only the tabular chapters
    python scripts/demo.py deep       # only the deep-RL chapters
"""
from __future__ import annotations

import sys
import time

import numpy as np

from rl_interview_lab.utils import set_global_seed


def banner(title: str) -> None:
    print("\n" + "=" * 64 + f"\n{title}\n" + "=" * 64)


def run_classical() -> None:
    from rl_interview_lab.envs import GridWorld
    from rl_interview_lab.classical import (
        value_iteration, mc_control_epsilon_greedy, q_learning, sarsa,
    )
    env = GridWorld()
    banner("Ch01-02  GridWorld + Value Iteration")
    policy, V, iters = value_iteration(env)
    print(f"value iteration converged in {iters} sweeps")
    print(env.render_policy(policy))
    banner("Ch03  Monte-Carlo control")
    mc_pi, _ = mc_control_epsilon_greedy(env, episodes=20000)
    print(env.render_policy(mc_pi))
    banner("Ch04  Q-learning vs SARSA")
    _, _, q_ret = q_learning(env)
    _, _, s_ret = sarsa(env)
    print(f"Q-learning last-500 mean return: {np.mean(q_ret[-500:]):+.3f}")
    print(f"SARSA      last-500 mean return: {np.mean(s_ret[-500:]):+.3f}")


def run_deep() -> None:
    from rl_interview_lab.deep.dqn import DQNAgent, DQNConfig
    from rl_interview_lab.deep.reinforce import ReinforceAgent, ReinforceConfig
    from rl_interview_lab.deep.a2c import A2CAgent, A2CConfig
    from rl_interview_lab.deep.ppo import PPOAgent, PPOConfig

    banner("Ch05  DQN (CartPole)")
    r = DQNAgent(DQNConfig(total_steps=8000)).train()
    print(f"DQN  episodes={len(r)}  mean(last 10)={np.mean(r[-10:]):.1f}")
    banner("Ch06  REINFORCE")
    h = ReinforceAgent(ReinforceConfig(episodes=200)).train()
    print(f"REINFORCE  first20={np.mean(h[:20]):.1f}  last20={np.mean(h[-20:]):.1f}")
    banner("Ch07  A2C")
    h = A2CAgent(A2CConfig(episodes=200)).train()
    print(f"A2C  first20={np.mean(h[:20]):.1f}  last20={np.mean(h[-20:]):.1f}")
    banner("Ch08  PPO")
    r = PPOAgent(PPOConfig(total_steps=24576)).train()
    print(f"PPO  episodes={len(r)}  last10={np.mean(r[-10:]):.1f}")


def run_advanced() -> None:
    banner("Ch09  Self-play tic-tac-toe")
    import rl_interview_lab.games.selfplay as sp
    Q = sp.train_selfplay(episodes=40000)
    print(f"learned {len(Q)} state tables")
    banner("Ch10  Sim2Real domain randomization")
    from rl_interview_lab.sim2real import RandomizedCartPole, evaluate_robustness
    env = RandomizedCartPole(); env.reset(seed=0)
    print(f"randomized masspole={env.unwrapped.masspole:.3f}")
    banner("Ch11  RLHF reward model + DPO")
    from rl_interview_lab.rlhf import train_reward_model, train_dpo_bandit
    _, acc, oracle = train_reward_model()
    print(f"reward model acc={acc:.3f} (oracle {oracle:.3f})")
    probs, best = train_dpo_bandit()
    print(f"DPO argmax={int(np.argmax(probs))} truly-best={best}")
    banner("Ch12  MARL independent Q-learning")
    from rl_interview_lab.marl import train_independent_q
    curve, _ = train_independent_q(episodes=15000)
    print(f"IQL capture rate start={curve[0]:.2f} end={curve[-1]:.2f}")


def main() -> None:
    set_global_seed(0)
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.time()
    if which in ("all", "classical"):
        run_classical()
    if which in ("all", "deep"):
        run_deep()
    if which in ("all", "advanced"):
        run_advanced()
    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
