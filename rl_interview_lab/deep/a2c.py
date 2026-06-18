"""Advantage Actor-Critic (A2C) (Chapter 7).

A2C replaces REINFORCE's Monte-Carlo return baseline with a *learned* critic
V(s). The policy (actor) is updated using the advantage A(s,a) = G - V(s), which
has far lower variance than the raw return, and the critic is trained by
regression onto the same returns. This is the conceptual bridge to PPO.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

from .networks import CategoricalPolicy, ValueNetwork
from .reinforce import discounted_returns


@dataclass
class A2CConfig:
    env_id: str = "CartPole-v1"
    episodes: int = 600
    gamma: float = 0.99
    lr_actor: float = 3e-3
    lr_critic: float = 1e-2
    entropy_coef: float = 0.01   # encourages exploration; prevents early collapse
    seed: int = 0


class A2CAgent:
    def __init__(self, cfg: A2CConfig):
        self.cfg = cfg
        self.env = gym.make(cfg.env_id)
        obs_dim = self.env.observation_space.shape[0]
        n_actions = self.env.action_space.n
        self.actor = CategoricalPolicy(obs_dim, n_actions)
        self.critic = ValueNetwork(obs_dim)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr_actor)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr_critic)

    def _run_episode(self, seed=None):
        obs, _ = self.env.reset(seed=seed)
        obs_buf, act_buf, rew_buf = [], [], []
        done = False
        while not done:
            obs_t = torch.as_tensor(obs, dtype=torch.float32)
            with torch.no_grad():
                action = self.actor.distribution(obs_t).sample()
            obs_buf.append(obs)
            act_buf.append(int(action.item()))
            obs, reward, terminated, truncated, _ = self.env.step(int(action.item()))
            rew_buf.append(reward)
            done = terminated or truncated
        return obs_buf, act_buf, rew_buf

    def train(self) -> List[float]:
        cfg = self.cfg
        history: List[float] = []
        for ep in range(cfg.episodes):
            obs_buf, act_buf, rew_buf = self._run_episode(seed=cfg.seed + ep)
            obs = torch.as_tensor(np.array(obs_buf), dtype=torch.float32)
            actions = torch.as_tensor(act_buf, dtype=torch.int64)
            returns = discounted_returns(rew_buf, cfg.gamma)

            values = self.critic(obs)
            advantages = (returns - values).detach()  # stop critic grad in actor
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            dist = self.actor.distribution(obs)
            log_probs = dist.log_prob(actions)
            actor_loss = -(log_probs * advantages).mean()
            entropy = dist.entropy().mean()
            actor_loss = actor_loss - cfg.entropy_coef * entropy

            critic_loss = nn.functional.mse_loss(values, returns)

            self.opt_actor.zero_grad()
            actor_loss.backward()
            self.opt_actor.step()

            self.opt_critic.zero_grad()
            critic_loss.backward()
            self.opt_critic.step()

            history.append(sum(rew_buf))
        self.env.close()
        return history


if __name__ == "__main__":
    torch.manual_seed(0)
    agent = A2CAgent(A2CConfig(episodes=150))
    hist = agent.train()
    print(f"A2C mean return (last 20): {np.mean(hist[-20:]):.1f}")
