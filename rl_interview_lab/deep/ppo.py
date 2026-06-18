"""Proximal Policy Optimization with a clipped surrogate objective (Chapter 8).

PPO is the workhorse of modern policy-gradient RL and the same algorithm that
underlies the RL stage of RLHF (Chapter 11). The two ideas that matter for
interviews are implemented here explicitly:

  1. Generalized Advantage Estimation (GAE) to trade bias against variance.
  2. The clipped surrogate, which bounds how far the policy can move per update
     without computing a hard KL constraint (the TRPO approach it replaces).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

from .networks import CategoricalPolicy, ValueNetwork


@dataclass
class PPOConfig:
    env_id: str = "CartPole-v1"
    total_steps: int = 60_000
    rollout_len: int = 2048      # transitions collected per policy update
    epochs: int = 10             # SGD passes over each rollout
    minibatch_size: int = 64
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2        # the epsilon in the clipped ratio
    lr: float = 3e-4
    entropy_coef: float = 0.0
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.02      # early-stop a batch if the policy moved too far
    seed: int = 0


class PPOAgent:
    def __init__(self, cfg: PPOConfig):
        self.cfg = cfg
        self.env = gym.make(cfg.env_id)
        self.obs_dim = self.env.observation_space.shape[0]
        self.n_actions = self.env.action_space.n
        self.actor = CategoricalPolicy(self.obs_dim, self.n_actions)
        self.critic = ValueNetwork(self.obs_dim)
        self.opt = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()), lr=cfg.lr
        )

    def _gae(self, rewards, values, dones, last_value):
        """Generalized Advantage Estimation (Schulman et al., 2016)."""
        cfg = self.cfg
        advantages = np.zeros_like(rewards, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            next_value = last_value if t == len(rewards) - 1 else values[t + 1]
            next_nonterminal = 1.0 - dones[t]
            delta = rewards[t] + cfg.gamma * next_value * next_nonterminal - values[t]
            gae = delta + cfg.gamma * cfg.gae_lambda * next_nonterminal * gae
            advantages[t] = gae
        returns = advantages + values
        return advantages, returns

    def _collect_rollout(self, obs):
        """Run the current policy for rollout_len steps, recording everything."""
        cfg = self.cfg
        obs_b, act_b, logp_b, rew_b, val_b, done_b = [], [], [], [], [], []
        ep_returns, ep_return = [], 0.0
        for _ in range(cfg.rollout_len):
            obs_t = torch.as_tensor(obs, dtype=torch.float32)
            with torch.no_grad():
                dist = self.actor.distribution(obs_t)
                action = dist.sample()
                value = self.critic(obs_t)
            obs_b.append(obs)
            act_b.append(int(action.item()))
            logp_b.append(float(dist.log_prob(action).item()))
            val_b.append(float(value.item()))

            obs, reward, terminated, truncated, _ = self.env.step(int(action.item()))
            rew_b.append(reward)
            done_b.append(float(terminated))  # truncation is not a true terminal
            ep_return += reward
            if terminated or truncated:
                ep_returns.append(ep_return)
                ep_return = 0.0
                obs, _ = self.env.reset()
        with torch.no_grad():
            last_value = float(self.critic(torch.as_tensor(obs, dtype=torch.float32)).item())
        rollout = dict(
            obs=np.array(obs_b, dtype=np.float32),
            actions=np.array(act_b, dtype=np.int64),
            log_probs=np.array(logp_b, dtype=np.float32),
            values=np.array(val_b, dtype=np.float32),
            rewards=np.array(rew_b, dtype=np.float32),
            dones=np.array(done_b, dtype=np.float32),
        )
        return rollout, obs, last_value, ep_returns

    def _update(self, rollout, last_value):
        cfg = self.cfg
        adv, returns = self._gae(rollout["rewards"], rollout["values"],
                                 rollout["dones"], last_value)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        obs = torch.as_tensor(rollout["obs"])
        actions = torch.as_tensor(rollout["actions"])
        old_logp = torch.as_tensor(rollout["log_probs"])
        adv_t = torch.as_tensor(adv)
        ret_t = torch.as_tensor(returns)

        n = len(obs)
        idx = np.arange(n)
        for _ in range(cfg.epochs):
            np.random.shuffle(idx)
            approx_kl = 0.0
            for start in range(0, n, cfg.minibatch_size):
                mb = idx[start:start + cfg.minibatch_size]
                dist = self.actor.distribution(obs[mb])
                new_logp = dist.log_prob(actions[mb])
                ratio = torch.exp(new_logp - old_logp[mb])

                # Clipped surrogate objective: take the pessimistic (min) bound.
                unclipped = ratio * adv_t[mb]
                clipped = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv_t[mb]
                policy_loss = -torch.min(unclipped, clipped).mean()

                value_pred = self.critic(obs[mb])
                value_loss = nn.functional.mse_loss(value_pred, ret_t[mb])
                entropy = dist.entropy().mean()

                loss = (policy_loss
                        + cfg.value_coef * value_loss
                        - cfg.entropy_coef * entropy)
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.critic.parameters()),
                    cfg.max_grad_norm,
                )
                self.opt.step()
                approx_kl = float((old_logp[mb] - new_logp).mean().item())
            if approx_kl > cfg.target_kl:  # trust-region-style early stop
                break

    def train(self) -> List[float]:
        cfg = self.cfg
        obs, _ = self.env.reset(seed=cfg.seed)
        all_returns: List[float] = []
        steps_done = 0
        while steps_done < cfg.total_steps:
            rollout, obs, last_value, ep_returns = self._collect_rollout(obs)
            self._update(rollout, last_value)
            steps_done += cfg.rollout_len
            all_returns.extend(ep_returns)
        self.env.close()
        return all_returns


if __name__ == "__main__":
    torch.manual_seed(0)
    np.random.seed(0)
    agent = PPOAgent(PPOConfig(total_steps=8192, rollout_len=2048))
    returns = agent.train()
    if returns:
        print(f"PPO episodes={len(returns)} mean(last 10)={np.mean(returns[-10:]):.1f}")
    else:
        print("PPO ran (no full episode finished in this short smoke test)")
