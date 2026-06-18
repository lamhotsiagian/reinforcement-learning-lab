"""Temporal-difference control: SARSA and Q-learning (Chapter 4).

TD methods bootstrap: they update toward an estimate that itself contains an
estimate, so they can learn online, step by step, from incomplete episodes.
SARSA is on-policy (it evaluates the policy it actually follows); Q-learning is
off-policy (it evaluates the greedy policy while following an exploratory one).
The one-line difference in the target is the entire interview lesson.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from ..envs.gridworld import GridWorld


def _epsilon_greedy(Q: np.ndarray, s: int, epsilon: float, rng) -> int:
    if rng.random() < epsilon:
        return int(rng.integers(Q.shape[1]))
    return int(np.argmax(Q[s]))


def q_learning(
    env: GridWorld,
    gamma: float = 0.95,
    alpha: float = 0.1,
    epsilon: float = 0.1,
    episodes: int = 5000,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, List[float]]:
    """Off-policy TD control.

    Target uses ``max_a' Q(s', a')`` -- the *greedy* next action -- regardless
    of what the behaviour policy actually does next. That decoupling is why
    Q-learning learns the optimal policy even while exploring randomly.
    """
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))
    returns: List[float] = []
    for _ in range(episodes):
        s = env.reset()
        ep_return, done = 0.0, False
        while not done:
            a = _epsilon_greedy(Q, s, epsilon, rng)
            s2, r, done, _ = env.step(a)
            td_target = r + (0.0 if done else gamma * np.max(Q[s2]))
            Q[s, a] += alpha * (td_target - Q[s, a])
            s, ep_return = s2, ep_return + r
        returns.append(ep_return)
    return np.argmax(Q, axis=1), Q, returns


def sarsa(
    env: GridWorld,
    gamma: float = 0.95,
    alpha: float = 0.1,
    epsilon: float = 0.1,
    episodes: int = 5000,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, List[float]]:
    """On-policy TD control.

    Target uses ``Q(s', a')`` for the action ``a'`` actually chosen by the same
    epsilon-greedy policy. SARSA therefore accounts for the cost of its own
    exploration and learns safer, more conservative policies near hazards.
    """
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))
    returns: List[float] = []
    for _ in range(episodes):
        s = env.reset()
        a = _epsilon_greedy(Q, s, epsilon, rng)
        ep_return, done = 0.0, False
        while not done:
            s2, r, done, _ = env.step(a)
            a2 = _epsilon_greedy(Q, s2, epsilon, rng)
            td_target = r + (0.0 if done else gamma * Q[s2, a2])
            Q[s, a] += alpha * (td_target - Q[s, a])
            s, a, ep_return = s2, a2, ep_return + r
        returns.append(ep_return)
    return np.argmax(Q, axis=1), Q, returns


if __name__ == "__main__":
    env = GridWorld()
    q_pi, _, q_ret = q_learning(env)
    s_pi, _, s_ret = sarsa(env)
    print(f"Q-learning mean return (last 500 eps): {np.mean(q_ret[-500:]):+.3f}")
    print(f"SARSA      mean return (last 500 eps): {np.mean(s_ret[-500:]):+.3f}")
    print("Q-learning policy:")
    print(env.render_policy(q_pi))
