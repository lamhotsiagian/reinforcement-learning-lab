"""Dynamic programming: policy iteration and value iteration (Chapter 2).

These are *planning* algorithms: they require the full MDP model
(``env.transitions``) and compute an optimal policy without ever sampling. They
are the ground truth the model-free chapters are implicitly approximating, which
is exactly why interviewers like to start here.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from ..envs.gridworld import GridWorld


def policy_evaluation(
    env: GridWorld, policy: np.ndarray, gamma: float, theta: float = 1e-8
) -> np.ndarray:
    """Iterative policy evaluation: solve V^pi via the Bellman expectation backup."""
    V = np.zeros(env.n_states)
    while True:
        delta = 0.0
        for s in range(env.n_states):
            if env.is_terminal(s):
                continue
            a = int(policy[s])
            v_new = sum(
                t.prob * (t.reward + gamma * V[t.next_state])
                for t in env.transitions(s, a)
            )
            delta = max(delta, abs(v_new - V[s]))
            V[s] = v_new
        if delta < theta:  # converged: the backup is a contraction in sup-norm
            break
    return V


def _greedy_policy(env: GridWorld, V: np.ndarray, gamma: float) -> np.ndarray:
    """One-step look-ahead: act greedily w.r.t. the current value estimate."""
    policy = np.zeros(env.n_states, dtype=int)
    for s in range(env.n_states):
        if env.is_terminal(s):
            continue
        q_sa = [
            sum(t.prob * (t.reward + gamma * V[t.next_state]) for t in env.transitions(s, a))
            for a in range(env.n_actions)
        ]
        policy[s] = int(np.argmax(q_sa))
    return policy


def policy_iteration(
    env: GridWorld, gamma: float = 0.95
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Alternate full evaluation and greedy improvement until the policy is stable.

    Returns (policy, V, n_iterations). Policy iteration converges in a finite
    number of iterations because there are finitely many deterministic policies
    and each improvement step is monotone.
    """
    policy = np.zeros(env.n_states, dtype=int)
    for iteration in range(1, 1000):
        V = policy_evaluation(env, policy, gamma)
        new_policy = _greedy_policy(env, V, gamma)
        if np.array_equal(new_policy, policy):
            return policy, V, iteration
        policy = new_policy
    return policy, V, iteration


def value_iteration(
    env: GridWorld, gamma: float = 0.95, theta: float = 1e-8
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Collapse evaluation+improvement into a single Bellman *optimality* backup.

    Value iteration is policy iteration with exactly one sweep of evaluation per
    improvement. It trades more outer iterations for far cheaper inner loops and
    is usually the better default.
    """
    V = np.zeros(env.n_states)
    for iteration in range(1, 100000):
        delta = 0.0
        for s in range(env.n_states):
            if env.is_terminal(s):
                continue
            q_sa = [
                sum(t.prob * (t.reward + gamma * V[t.next_state]) for t in env.transitions(s, a))
                for a in range(env.n_actions)
            ]
            v_new = max(q_sa)
            delta = max(delta, abs(v_new - V[s]))
            V[s] = v_new
        if delta < theta:
            break
    policy = _greedy_policy(env, V, gamma)
    return policy, V, iteration


if __name__ == "__main__":
    env = GridWorld()
    pi_policy, pi_V, pi_iters = policy_iteration(env)
    vi_policy, vi_V, vi_iters = value_iteration(env)
    print(f"Policy iteration converged in {pi_iters} policy updates")
    print(f"Value  iteration converged in {vi_iters} sweeps")
    print(f"Policies identical: {np.array_equal(pi_policy, vi_policy)}")
    print("Optimal policy:")
    print(env.render_policy(vi_policy))
