"""Self-play tabular Q-learning on Tic-Tac-Toe (Chapter 9).

This is a deliberately small, fully readable illustration of the idea behind
AlphaZero-style systems: an agent improves by playing against copies of itself,
so the opponent distribution gets harder exactly as fast as the agent does. We
use tabular Q-values keyed on the board string, which is feasible because
tic-tac-toe has fewer than 6,000 reachable states.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

WIN_LINES = [
    (0, 1, 2), (3, 4, 5), (6, 7, 8),   # rows
    (0, 3, 6), (1, 4, 7), (2, 5, 8),   # cols
    (0, 4, 8), (2, 4, 6),              # diagonals
]


class TicTacToe:
    """Board is a length-9 tuple of {0 empty, 1 player-X, 2 player-O}."""

    def __init__(self) -> None:
        self.board = [0] * 9
        self.current = 1

    def reset(self) -> Tuple[int, ...]:
        self.board = [0] * 9
        self.current = 1
        return tuple(self.board)

    def legal_actions(self) -> List[int]:
        return [i for i, v in enumerate(self.board) if v == 0]

    def winner(self) -> Optional[int]:
        for a, b, c in WIN_LINES:
            if self.board[a] != 0 and self.board[a] == self.board[b] == self.board[c]:
                return self.board[a]
        if all(v != 0 for v in self.board):
            return 0  # draw
        return None

    def step(self, action: int) -> Tuple[Tuple[int, ...], float, bool]:
        assert self.board[action] == 0, "illegal move"
        self.board[action] = self.current
        w = self.winner()
        done = w is not None
        # Reward is from the perspective of the player who just moved.
        reward = 1.0 if w == self.current else (0.0 if w in (0, None) else -1.0)
        self.current = 2 if self.current == 1 else 1
        return tuple(self.board), reward, done


def _state_key(board: Tuple[int, ...], player: int) -> str:
    return f"{player}|" + "".join(map(str, board))


def train_selfplay(
    episodes: int = 200_000, alpha: float = 0.2, gamma: float = 0.99,
    epsilon: float = 0.25, seed: int = 0,
) -> Dict[str, np.ndarray]:
    """Train a single shared Q-table by self-play.

    Both players read and write the *same* table; because rewards are stored
    from the moving player's perspective, one table represents an optimal policy
    for either side. We update each player's move only once we know the outcome
    of the opponent's reply (a two-ply credit assignment).
    """
    rng = np.random.default_rng(seed)
    Q: Dict[str, np.ndarray] = {}

    def get_q(board, player):
        key = _state_key(board, player)
        if key not in Q:
            Q[key] = np.zeros(9)
        return Q[key]

    for _ in range(episodes):
        game = TicTacToe()
        board = game.reset()
        # Track the last (state, action) per player for delayed updates.
        last: Dict[int, Optional[Tuple[Tuple[int, ...], int]]] = {1: None, 2: None}
        done = False
        while not done:
            player = game.current
            q = get_q(board, player)
            legal = game.legal_actions()
            if rng.random() < epsilon:
                action = int(rng.choice(legal))
            else:
                masked = np.full(9, -np.inf)
                masked[legal] = q[legal]
                action = int(np.argmax(masked))

            next_board, reward, done = game.step(action)

            if done:
                # Final move: terminal target is just the reward.
                q[action] += alpha * (reward - q[action])
                # The opponent's previous move led into a loss/draw: propagate.
                if last[game.current] is not None:  # game.current is the loser now
                    pb, pa = last[game.current]
                    pq = get_q(pb, game.current)
                    pq[pa] += alpha * (-reward - pq[pa])
            else:
                if last[player] is not None:
                    pb, pa = last[player]
                    pq = get_q(pb, player)
                    # Bootstrap from this player's new position (max over legal).
                    nq = get_q(board, player)
                    pq[pa] += alpha * (gamma * np.max(nq) - pq[pa])
                last[player] = (board, action)
                board = next_board
    return Q


def greedy_move(Q: Dict[str, np.ndarray], game: TicTacToe) -> int:
    key = _state_key(tuple(game.board), game.current)
    legal = game.legal_actions()
    if key not in Q:
        return int(legal[0])
    masked = np.full(9, -np.inf)
    masked[legal] = Q[key][legal]
    return int(np.argmax(masked))


if __name__ == "__main__":
    Q = train_selfplay(episodes=60_000)
    print(f"Learned {len(Q)} state-action tables via self-play.")
    # Evaluate vs a random opponent over 500 games as player X.
    rng = np.random.default_rng(1)
    wins = draws = losses = 0
    for _ in range(500):
        g = TicTacToe(); g.reset(); done = False; result = None
        while not done:
            if g.current == 1:
                a = greedy_move(Q, g)
            else:
                a = int(rng.choice(g.legal_actions()))
            _, _, done = g.step(a)
            result = g.winner()
        wins += result == 1; draws += result == 0; losses += result == 2
    print(f"vs random  ->  wins={wins} draws={draws} losses={losses}")
