"""Shared neural-network building blocks for the deep-RL chapters.

Keeping the function approximators in one place lets every agent (DQN,
REINFORCE, A2C, PPO) share an identical backbone, so the book can compare
*algorithms* rather than accidentally comparing network capacities.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


def mlp(sizes: Sequence[int], activation=nn.Tanh, output_activation=nn.Identity) -> nn.Sequential:
    """Build a plain multilayer perceptron from a list of layer widths."""
    layers = []
    for i in range(len(sizes) - 1):
        act = activation if i < len(sizes) - 2 else output_activation
        layers += [nn.Linear(sizes[i], sizes[i + 1]), act()]
    return nn.Sequential(*layers)


class MLP(nn.Module):
    """A configurable MLP head used as the DQN Q-network."""

    def __init__(self, obs_dim: int, n_actions: int, hidden=(128, 128)):
        super().__init__()
        self.net = mlp([obs_dim, *hidden, n_actions], activation=nn.ReLU)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CategoricalPolicy(nn.Module):
    """A stochastic policy over discrete actions: outputs a Categorical dist."""

    def __init__(self, obs_dim: int, n_actions: int, hidden=(64, 64)):
        super().__init__()
        self.logits_net = mlp([obs_dim, *hidden, n_actions])

    def distribution(self, obs: torch.Tensor) -> torch.distributions.Categorical:
        return torch.distributions.Categorical(logits=self.logits_net(obs))

    def forward(self, obs: torch.Tensor):
        """Return (sampled action, log-prob of that action)."""
        dist = self.distribution(obs)
        action = dist.sample()
        return action, dist.log_prob(action)


class ValueNetwork(nn.Module):
    """A state-value baseline V(s) for actor-critic / PPO."""

    def __init__(self, obs_dim: int, hidden=(64, 64)):
        super().__init__()
        self.v_net = mlp([obs_dim, *hidden, 1])

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.v_net(obs).squeeze(-1)
