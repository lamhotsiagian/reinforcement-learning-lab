"""GridWorld: the canonical tabular MDP (Chapter 1).

This single environment is reused by every classical-RL chapter (DP, Monte
Carlo, TD). It exposes two complementary interfaces:

  * A *model* interface (``transitions``) that returns the full
    ``P(s', r | s, a)`` distribution. Dynamic programming needs this because it
    plans against a known model.
  * A *sampling* interface (``reset`` / ``step``) in the Gymnasium style.
    Monte-Carlo and TD methods are model-free and only ever sample.

Keeping both on one object is deliberate: it lets the book show, on identical
dynamics, exactly what changes when you move from planning to learning.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

State = int
Action = int

# Action encoding. Keeping it explicit avoids magic numbers downstream.
UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
ACTION_DELTAS: Dict[Action, Tuple[int, int]] = {
    UP: (-1, 0),
    RIGHT: (0, 1),
    DOWN: (1, 0),
    LEFT: (0, -1),
}
ACTION_NAMES = {UP: "^", RIGHT: ">", DOWN: "v", LEFT: "<"}


@dataclass(frozen=True)
class Transition:
    """One outcome branch of taking ``action`` in a state."""

    prob: float
    next_state: State
    reward: float
    done: bool


class GridWorld:
    """A windy, slippery grid with a goal, a pit, and walls.

    Parameters
    ----------
    rows, cols : grid dimensions.
    start : starting cell as (row, col).
    goal : terminal cell with ``goal_reward``.
    pit : terminal cell with ``pit_reward`` (a trap).
    walls : impassable cells; attempting to enter one is a no-op.
    step_reward : per-step cost that incentivises short paths.
    slip_prob : with this probability the intended action is replaced by a
        random perpendicular action. This makes the MDP *stochastic*, which is
        what forces agents to learn robust policies rather than memorised paths.
    """

    def __init__(
        self,
        rows: int = 4,
        cols: int = 4,
        start: Tuple[int, int] = (3, 0),
        goal: Tuple[int, int] = (0, 3),
        pit: Tuple[int, int] = (1, 3),
        walls: Tuple[Tuple[int, int], ...] = ((1, 1), (2, 1)),
        step_reward: float = -0.04,
        goal_reward: float = 1.0,
        pit_reward: float = -1.0,
        slip_prob: float = 0.1,
        seed: int = 0,
    ) -> None:
        self.rows, self.cols = rows, cols
        self.start = start
        self.goal = goal
        self.pit = pit
        self.walls = set(walls)
        self.step_reward = step_reward
        self.goal_reward = goal_reward
        self.pit_reward = pit_reward
        self.slip_prob = slip_prob
        self.n_states = rows * cols
        self.n_actions = 4
        self._rng = np.random.default_rng(seed)
        self._agent: State = self.encode(start)

    # ----- state <-> coordinate helpers ------------------------------------
    def encode(self, cell: Tuple[int, int]) -> State:
        return cell[0] * self.cols + cell[1]

    def decode(self, state: State) -> Tuple[int, int]:
        return divmod(state, self.cols)

    def is_terminal(self, state: State) -> bool:
        return state in (self.encode(self.goal), self.encode(self.pit))

    def _move(self, cell: Tuple[int, int], action: Action) -> Tuple[int, int]:
        dr, dc = ACTION_DELTAS[action]
        nr, nc = cell[0] + dr, cell[1] + dc
        # Off-grid or into a wall => stay put (bump).
        if not (0 <= nr < self.rows and 0 <= nc < self.cols):
            return cell
        if (nr, nc) in self.walls:
            return cell
        return (nr, nc)

    # ----- MODEL interface (used by dynamic programming) -------------------
    def transitions(self, state: State, action: Action) -> List[Transition]:
        """Full P(s', r | s, a) for one (state, action) pair."""
        if self.is_terminal(state):
            return [Transition(1.0, state, 0.0, True)]

        cell = self.decode(state)
        # The intended action plus the two perpendicular "slip" actions.
        perpendicular = {
            UP: (LEFT, RIGHT),
            DOWN: (LEFT, RIGHT),
            LEFT: (UP, DOWN),
            RIGHT: (UP, DOWN),
        }[action]
        outcomes: Dict[Action, float] = {action: 1.0 - self.slip_prob}
        for slip in perpendicular:
            outcomes[slip] = outcomes.get(slip, 0.0) + self.slip_prob / 2.0

        result: List[Transition] = []
        for act, prob in outcomes.items():
            nxt_cell = self._move(cell, act)
            nxt = self.encode(nxt_cell)
            reward, done = self._reward(nxt)
            result.append(Transition(prob, nxt, reward, done))
        return result

    def _reward(self, next_state: State) -> Tuple[float, bool]:
        if next_state == self.encode(self.goal):
            return self.goal_reward, True
        if next_state == self.encode(self.pit):
            return self.pit_reward, True
        return self.step_reward, False

    # ----- SAMPLING interface (used by MC and TD) --------------------------
    def reset(self, *, random_start: bool = False) -> State:
        """Return the initial state. ``random_start`` enables exploring-starts."""
        if random_start:
            valid = [
                s
                for s in range(self.n_states)
                if not self.is_terminal(s) and self.decode(s) not in self.walls
            ]
            self._agent = int(self._rng.choice(valid))
        else:
            self._agent = self.encode(self.start)
        return self._agent

    def step(self, action: Action) -> Tuple[State, float, bool, dict]:
        """Sample one transition (Gymnasium-style 4-tuple)."""
        branches = self.transitions(self._agent, action)
        probs = np.array([b.prob for b in branches])
        idx = self._rng.choice(len(branches), p=probs / probs.sum())
        chosen = branches[idx]
        self._agent = chosen.next_state
        return chosen.next_state, chosen.reward, chosen.done, {}

    # ----- rendering -------------------------------------------------------
    def render_policy(self, policy: np.ndarray) -> str:
        """ASCII map of a greedy policy; goal=G, pit=X, wall=#."""
        lines = []
        for r in range(self.rows):
            row = []
            for c in range(self.cols):
                cell = (r, c)
                s = self.encode(cell)
                if cell == self.goal:
                    row.append(" G ")
                elif cell == self.pit:
                    row.append(" X ")
                elif cell in self.walls:
                    row.append(" # ")
                else:
                    row.append(f" {ACTION_NAMES[int(policy[s])]} ")
            lines.append("|".join(row))
        return "\n".join(lines)


if __name__ == "__main__":
    # Smoke test: take 5 random steps and print the trajectory.
    env = GridWorld(seed=42)
    s = env.reset()
    print(f"start state={s} cell={env.decode(s)}")
    for t in range(5):
        a = t % 4
        s, r, done, _ = env.step(a)
        print(f"t={t} action={ACTION_NAMES[a]} -> state={s} reward={r:+.2f} done={done}")
        if done:
            break
