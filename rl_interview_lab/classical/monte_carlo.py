"""Monte-Carlo prediction and control (Chapter 3).

Monte-Carlo methods are the first *model-free* algorithms in the book: they
learn purely from sampled, complete episodes and never look at
``env.transitions``. They are unbiased (they average actual returns) but
high-variance, and they only apply to episodic tasks.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict

import numpy as np

from ..envs.gridworld import GridWorld


def mc_prediction(
    env: GridWorld, policy: np.ndarray, gamma: float = 0.95, episodes: int = 20000
) -> np.ndarray:
    """First-visit MC estimate of V^pi using incremental averaging."""
    V = np.zeros(env.n_states)
    counts = np.zeros(env.n_states)
    for _ in range(episodes):
        trajectory = _rollout(env, policy)
        G = 0.0
        visited = set()
        for s, _a, r in reversed(trajectory):
            G = gamma * G + r
            if s not in visited:  # first-visit: only the first occurrence counts
                visited.add(s)
                counts[s] += 1
                V[s] += (G - V[s]) / counts[s]  # running mean, no list retained
    return V


def mc_control_epsilon_greedy(
    env: GridWorld,
    gamma: float = 0.95,
    episodes: int = 50000,
    epsilon: float = 0.1,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """On-policy first-visit MC control with an epsilon-greedy behaviour policy.

    We learn Q (not V) because, without a model, a value function alone cannot
    be turned into a policy -- you would need ``transitions`` to act greedily.
    Q makes the greedy step model-free.
    """
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))
    counts = np.zeros((env.n_states, env.n_actions))

    for _ in range(episodes):
        trajectory = _rollout_q(env, Q, epsilon, rng)
        G = 0.0
        visited = set()
        for s, a, r in reversed(trajectory):
            G = gamma * G + r
            if (s, a) not in visited:
                visited.add((s, a))
                counts[s, a] += 1
                Q[s, a] += (G - Q[s, a]) / counts[s, a]
    greedy = np.argmax(Q, axis=1)
    return greedy, Q


def _rollout(env: GridWorld, policy: np.ndarray, max_steps: int = 200):
    s = env.reset(random_start=True)  # exploring starts cover the state space
    traj = []
    for _ in range(max_steps):
        a = int(policy[s])
        s2, r, done, _ = env.step(a)
        traj.append((s, a, r))
        s = s2
        if done:
            break
    return traj


def _rollout_q(env: GridWorld, Q: np.ndarray, epsilon: float, rng, max_steps: int = 200):
    s = env.reset(random_start=True)
    traj = []
    for _ in range(max_steps):
        if rng.random() < epsilon:
            a = int(rng.integers(env.n_actions))
        else:
            a = int(np.argmax(Q[s]))
        s2, r, done, _ = env.step(a)
        traj.append((s, a, r))
        s = s2
        if done:
            break
    return traj


if __name__ == "__main__":
    env = GridWorld()
    policy, Q = mc_control_epsilon_greedy(env, episodes=30000)
    print("MC-control greedy policy:")
    print(env.render_policy(policy))
