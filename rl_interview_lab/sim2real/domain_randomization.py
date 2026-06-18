"""Domain randomization for sim-to-real transfer (Chapter 10).

The core sim-to-real idea is brutally simple and surprisingly effective: instead
of training in one perfectly-tuned simulator (which the policy will overfit to),
randomize the simulator's physical parameters every episode. The policy is then
forced to learn a strategy that works across a *distribution* of dynamics, which
is what lets it survive the reality gap.

Here we wrap Gymnasium's CartPole and randomize pole mass, pole length, and
gravity per episode, then measure how a policy degrades as the test dynamics
drift away from the nominal values.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Tuple

import gymnasium as gym
import numpy as np


@dataclass
class RandomizationRanges:
    masspole: Tuple[float, float] = (0.05, 0.5)
    length: Tuple[float, float] = (0.3, 0.7)
    gravity: Tuple[float, float] = (8.0, 12.0)


class RandomizedCartPole(gym.Wrapper):
    """Resample physics parameters on every ``reset`` (training-time DR)."""

    def __init__(self, ranges: RandomizationRanges = None, seed: int = 0):
        super().__init__(gym.make("CartPole-v1"))
        self.ranges = ranges or RandomizationRanges()
        self._rng = np.random.default_rng(seed)

    def reset(self, **kwargs):
        u = self.unwrapped
        u.masspole = self._rng.uniform(*self.ranges.masspole)
        u.length = self._rng.uniform(*self.ranges.length)
        u.gravity = self._rng.uniform(*self.ranges.gravity)
        # CartPole caches derived quantities; recompute them after the change.
        u.total_mass = u.masspole + u.masscart
        u.polemass_length = u.masspole * u.length
        return self.env.reset(**kwargs)


def set_physics(env: gym.Env, masspole: float, length: float, gravity: float) -> None:
    """Pin a single fixed dynamics configuration (test-time evaluation)."""
    u = env.unwrapped
    u.masspole, u.length, u.gravity = masspole, length, gravity
    u.total_mass = u.masspole + u.masscart
    u.polemass_length = u.masspole * u.length


def evaluate_robustness(
    policy_fn: Callable[[np.ndarray], int],
    masspole_grid=(0.1, 0.3, 0.5),
    episodes: int = 20,
    seed: int = 0,
) -> Dict[float, float]:
    """Return mean return at each test-time pole mass for a given policy.

    A robust (domain-randomized) policy shows a flat curve here; a policy
    overfit to nominal dynamics shows a sharp cliff as mass drifts.
    """
    env = gym.make("CartPole-v1")
    rng = np.random.default_rng(seed)
    results: Dict[float, float] = {}
    for mass in masspole_grid:
        set_physics(env, masspole=mass, length=0.5, gravity=9.8)
        returns = []
        for ep in range(episodes):
            obs, _ = env.reset(seed=int(rng.integers(1_000_000)))
            done, total = False, 0.0
            while not done:
                action = policy_fn(obs)
                obs, r, term, trunc, _ = env.step(action)
                total += r
                done = term or trunc
            returns.append(total)
        results[mass] = float(np.mean(returns))
    env.close()
    return results


if __name__ == "__main__":
    # A trivial energy-pumping heuristic policy stands in for a trained one so
    # this file runs without a checkpoint; it still shows the evaluation harness.
    def heuristic(obs):
        # Push in the direction the pole is falling.
        return 1 if obs[2] + obs[3] > 0 else 0

    env = RandomizedCartPole()
    obs, _ = env.reset(seed=0)
    print(f"randomized dynamics: masspole={env.unwrapped.masspole:.3f} "
          f"length={env.unwrapped.length:.3f} gravity={env.unwrapped.gravity:.2f}")
    curve = evaluate_robustness(heuristic)
    for mass, ret in curve.items():
        print(f"test masspole={mass:.2f} -> mean return {ret:.1f}")
