"""REINFORCE: Monte-Carlo policy gradient (Chapter 6).

REINFORCE optimises the policy directly by ascending the gradient of expected
return. The estimator is unbiased but high-variance, so we subtract a simple
return baseline (the batch mean) -- the smallest possible variance-reduction
trick, and a natural lead-in to actor-critic in Chapter 7.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import gymnasium as gym
import numpy as np
import torch

from .networks import CategoricalPolicy


@dataclass
class ReinforceConfig:
    env_id: str = "CartPole-v1"
    episodes: int = 600
    gamma: float = 0.99
    lr: float = 5e-3
    use_baseline: bool = True
    seed: int = 0


def discounted_returns(rewards: List[float], gamma: float) -> torch.Tensor:
    """Compute the return-to-go G_t for every timestep, vectorised backwards."""
    g, out = 0.0, []
    for r in reversed(rewards):
        g = r + gamma * g
        out.append(g)
    out.reverse()
    return torch.tensor(out, dtype=torch.float32)


class ReinforceAgent:
    def __init__(self, cfg: ReinforceConfig):
        self.cfg = cfg
        self.env = gym.make(cfg.env_id)
        obs_dim = self.env.observation_space.shape[0]
        n_actions = self.env.action_space.n
        self.policy = CategoricalPolicy(obs_dim, n_actions)
        self.opt = torch.optim.Adam(self.policy.parameters(), lr=cfg.lr)

    def _run_episode(self, seed=None):
        obs, _ = self.env.reset(seed=seed)
        log_probs, rewards = [], []
        done = False
        while not done:
            obs_t = torch.as_tensor(obs, dtype=torch.float32)
            dist = self.policy.distribution(obs_t)
            action = dist.sample()
            log_probs.append(dist.log_prob(action))
            obs, reward, terminated, truncated, _ = self.env.step(int(action.item()))
            rewards.append(reward)
            done = terminated or truncated
        return torch.stack(log_probs), rewards

    def train(self) -> List[float]:
        cfg = self.cfg
        history: List[float] = []
        for ep in range(cfg.episodes):
            log_probs, rewards = self._run_episode(seed=cfg.seed + ep)
            returns = discounted_returns(rewards, cfg.gamma)
            if cfg.use_baseline:
                # Whitening the returns is a variance reduction that leaves the
                # gradient unbiased (the baseline does not depend on the action).
                returns = (returns - returns.mean()) / (returns.std() + 1e-8)
            loss = -(log_probs * returns).sum()  # ascend => minimise negative
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            history.append(sum(rewards))
        self.env.close()
        return history


if __name__ == "__main__":
    torch.manual_seed(0)
    agent = ReinforceAgent(ReinforceConfig(episodes=150))
    hist = agent.train()
    print(f"REINFORCE mean return (last 20): {np.mean(hist[-20:]):.1f}")
