"""Independent Q-Learning (IQL) on a cooperative pursuit grid (Chapter 12).

IQL is the simplest MARL baseline: every agent runs its own Q-learning and
treats the other agents as part of the environment. This is also its central
weakness -- from any one agent's view the environment is *non-stationary*,
because the others are learning and changing their policies simultaneously, so
the convergence guarantees of single-agent Q-learning no longer hold.

The task: two predators must *both* be adjacent to a prey on the same step to
capture it. This requires coordination, which IQL can sometimes achieve but
often fails to, illustrating exactly why centralized-training methods (QMIX,
MADDPG) were invented.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)]  # U D L R stay


class PursuitGrid:
    """A small toroidal grid with two predators and one (fixed) prey."""

    def __init__(self, size: int = 5, seed: int = 0):
        self.size = size
        self.n_agents = 2
        self.n_actions = len(MOVES)
        self._rng = np.random.default_rng(seed)
        self.prey = (size // 2, size // 2)
        self.reset()

    def reset(self) -> Tuple:
        self.pos = [self._rand_cell(), self._rand_cell()]
        return self._obs()

    def _rand_cell(self):
        return (int(self._rng.integers(self.size)), int(self._rng.integers(self.size)))

    def _obs(self) -> Tuple:
        # Each agent observes both predators' positions relative to the prey.
        return tuple(((p[0] - self.prey[0]) % self.size,
                      (p[1] - self.prey[1]) % self.size) for p in self.pos)

    def _adjacent(self, cell) -> bool:
        dr = min((cell[0] - self.prey[0]) % self.size, (self.prey[0] - cell[0]) % self.size)
        dc = min((cell[1] - self.prey[1]) % self.size, (self.prey[1] - cell[1]) % self.size)
        return (dr + dc) == 1

    def step(self, actions: List[int]) -> Tuple[Tuple, float, bool]:
        for i, a in enumerate(actions):
            dr, dc = MOVES[a]
            self.pos[i] = ((self.pos[i][0] + dr) % self.size,
                           (self.pos[i][1] + dc) % self.size)
        both_adjacent = self._adjacent(self.pos[0]) and self._adjacent(self.pos[1])
        reward = 1.0 if both_adjacent else -0.05  # shared team reward
        return self._obs(), reward, both_adjacent


def train_independent_q(
    episodes: int = 40_000, alpha: float = 0.1, gamma: float = 0.95,
    epsilon: float = 0.2, max_steps: int = 30, seed: int = 0,
) -> Tuple[List[float], List[Dict]]:
    """Two independent tabular Q-learners sharing only the team reward."""
    env = PursuitGrid(seed=seed)
    rng = np.random.default_rng(seed)
    Q = [defaultdict(lambda: np.zeros(env.n_actions)) for _ in range(env.n_agents)]
    capture_curve: List[float] = []
    window: List[int] = []

    for ep in range(episodes):
        obs = env.reset()
        done = False
        for _ in range(max_steps):
            actions = []
            for i in range(env.n_agents):
                if rng.random() < epsilon:
                    actions.append(int(rng.integers(env.n_actions)))
                else:
                    actions.append(int(np.argmax(Q[i][obs])))
            next_obs, reward, done = env.step(actions)
            for i in range(env.n_agents):
                target = reward + (0.0 if done else gamma * np.max(Q[i][next_obs]))
                Q[i][obs][actions[i]] += alpha * (target - Q[i][obs][actions[i]])
            obs = next_obs
            if done:
                break
        window.append(1 if done else 0)
        if len(window) == 500:
            capture_curve.append(sum(window) / len(window))
            window = []
    return capture_curve, Q


if __name__ == "__main__":
    curve, _ = train_independent_q(episodes=20_000)
    if curve:
        print(f"IQL capture rate: start={curve[0]:.2f} -> end={curve[-1]:.2f}")
    print("Note: IQL coordination is unstable -- this is the point of the chapter.")
