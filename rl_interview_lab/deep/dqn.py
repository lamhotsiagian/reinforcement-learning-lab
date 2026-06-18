"""Deep Q-Network with experience replay and a target network (Chapter 5).

This is a faithful, readable implementation of the two ideas from Mnih et al.
(2015) that make Q-learning work with a neural function approximator:
experience replay and a periodically-synced target network. It also includes
the Double-DQN target (van Hasselt et al., 2016) as a one-line toggle, because
"how would you reduce overestimation?" is a near-guaranteed follow-up.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

from .networks import MLP
from .replay_buffer import ReplayBuffer


@dataclass
class DQNConfig:
    env_id: str = "CartPole-v1"
    total_steps: int = 30_000
    buffer_size: int = 50_000
    batch_size: int = 128
    gamma: float = 0.99
    lr: float = 1e-3
    start_learning: int = 1_000          # warm-up before the first gradient step
    train_every: int = 1
    target_sync_every: int = 500         # hard update of theta^- every N steps
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 10_000
    double_dqn: bool = True
    seed: int = 0
    hidden: tuple = field(default_factory=lambda: (128, 128))


class DQNAgent:
    def __init__(self, cfg: DQNConfig):
        self.cfg = cfg
        self.env = gym.make(cfg.env_id)
        obs_dim = self.env.observation_space.shape[0]
        n_actions = self.env.action_space.n

        self.q = MLP(obs_dim, n_actions, cfg.hidden)
        self.q_target = MLP(obs_dim, n_actions, cfg.hidden)
        self.q_target.load_state_dict(self.q.state_dict())  # start synced
        self.q_target.eval()

        self.opt = torch.optim.Adam(self.q.parameters(), lr=cfg.lr)
        self.buffer = ReplayBuffer(cfg.buffer_size, obs_dim, cfg.seed)
        self.n_actions = n_actions
        self._rng = np.random.default_rng(cfg.seed)

    def epsilon(self, step: int) -> float:
        """Linear decay from eps_start to eps_end over eps_decay_steps."""
        frac = min(1.0, step / self.cfg.eps_decay_steps)
        return self.cfg.eps_start + frac * (self.cfg.eps_end - self.cfg.eps_start)

    @torch.no_grad()
    def act(self, obs: np.ndarray, eps: float) -> int:
        if self._rng.random() < eps:
            return int(self._rng.integers(self.n_actions))
        q_values = self.q(torch.as_tensor(obs, dtype=torch.float32))
        return int(torch.argmax(q_values).item())

    def _compute_loss(self, batch) -> torch.Tensor:
        q_pred = self.q(batch.obs).gather(1, batch.actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            if self.cfg.double_dqn:
                # Decouple selection (online net) from evaluation (target net).
                next_actions = self.q(batch.next_obs).argmax(dim=1, keepdim=True)
                next_q = self.q_target(batch.next_obs).gather(1, next_actions).squeeze(1)
            else:
                next_q = self.q_target(batch.next_obs).max(dim=1).values
            target = batch.rewards + self.cfg.gamma * next_q * (1.0 - batch.dones)
        # Huber loss is more robust to the occasional large TD error than MSE.
        return nn.functional.smooth_l1_loss(q_pred, target)

    def train(self) -> List[float]:
        cfg = self.cfg
        episode_returns: List[float] = []
        obs, _ = self.env.reset(seed=cfg.seed)
        ep_return = 0.0

        for step in range(1, cfg.total_steps + 1):
            eps = self.epsilon(step)
            action = self.act(obs, eps)
            next_obs, reward, terminated, truncated, _ = self.env.step(action)
            done = terminated or truncated
            # Only `terminated` is a true MDP terminal; truncation is a time
            # limit and must NOT zero out the bootstrap. We store `terminated`.
            self.buffer.add(obs, action, reward, next_obs, terminated)
            obs = next_obs
            ep_return += reward

            if done:
                episode_returns.append(ep_return)
                obs, _ = self.env.reset()
                ep_return = 0.0

            if len(self.buffer) >= cfg.start_learning and step % cfg.train_every == 0:
                batch = self.buffer.sample(cfg.batch_size)
                loss = self._compute_loss(batch)
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
                self.opt.step()

            if step % cfg.target_sync_every == 0:
                self.q_target.load_state_dict(self.q.state_dict())

        self.env.close()
        return episode_returns


if __name__ == "__main__":
    torch.manual_seed(0)
    agent = DQNAgent(DQNConfig(total_steps=8000))
    returns = agent.train()
    last = returns[-20:] if len(returns) >= 20 else returns
    print(f"DQN finished. episodes={len(returns)} "
          f"mean(last 20)={np.mean(last):.1f}")
