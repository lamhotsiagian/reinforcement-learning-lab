"""Bradley-Terry reward modeling from pairwise preferences (Chapter 11).

The reward model is the heart of RLHF. Humans rarely give absolute scores; they
say "A is better than B". The Bradley-Terry model turns those pairwise
preferences into a scalar reward by maximising the log-likelihood that the
preferred item has the higher reward:

    P(A > B) = sigmoid(r(A) - r(B))

We learn r as a small MLP over feature vectors. In a real LLM pipeline the
features would be the policy model's hidden states and r would be a scalar head,
but the loss and the failure modes are identical at this toy scale.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn


class BradleyTerryRewardModel(nn.Module):
    def __init__(self, feature_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


@dataclass
class RewardModelConfig:
    feature_dim: int = 8
    epochs: int = 300
    lr: float = 5e-3
    weight_decay: float = 1e-2   # L2 penalty curbs reward over-fitting to noise
    seed: int = 0


def _synthetic_preferences(cfg: RewardModelConfig, n_pairs: int = 2000):
    """Generate (chosen, rejected) pairs from a hidden 'true' linear reward."""
    rng = np.random.default_rng(cfg.seed)
    true_w = rng.normal(size=cfg.feature_dim)
    a = rng.normal(size=(n_pairs, cfg.feature_dim)).astype(np.float32)
    b = rng.normal(size=(n_pairs, cfg.feature_dim)).astype(np.float32)
    # Label by the latent reward, with 10% noisy (irrational) labels -- exactly
    # the kind of annotator noise that makes reward models miscalibrated.
    ra, rb = a @ true_w, b @ true_w
    chosen_is_a = ra > rb
    flip = rng.random(n_pairs) < 0.10
    chosen_is_a = np.where(flip, ~chosen_is_a, chosen_is_a)
    chosen = np.where(chosen_is_a[:, None], a, b)
    rejected = np.where(chosen_is_a[:, None], b, a)
    return torch.tensor(chosen), torch.tensor(rejected), true_w


def train_reward_model(cfg: RewardModelConfig = RewardModelConfig()):
    """Fit a Bradley-Terry reward model and report ranking accuracy.

    Returns (model, held_out_accuracy, oracle_accuracy). The oracle is the
    accuracy of the *true* latent reward against the noisy held-out labels -- it
    is the best any model could do, and it is well below 1.0 precisely because
    10% of labels are flipped and many pairs are near-ties. Reporting it stops
    the learned number from looking artificially bad.
    """
    torch.manual_seed(cfg.seed)
    chosen, rejected, true_w = _synthetic_preferences(cfg)
    model = BradleyTerryRewardModel(cfg.feature_dim)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    n = len(chosen)
    split = int(0.8 * n)
    for _ in range(cfg.epochs):
        r_chosen = model(chosen[:split])
        r_rejected = model(rejected[:split])
        # Negative log-likelihood of the Bradley-Terry model == -log sigmoid(diff)
        loss = -nn.functional.logsigmoid(r_chosen - r_rejected).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    w = torch.tensor(true_w, dtype=torch.float32)
    with torch.no_grad():
        acc = (model(chosen[split:]) > model(rejected[split:])).float().mean().item()
        oracle = ((chosen[split:] @ w) > (rejected[split:] @ w)).float().mean().item()
    return model, acc, oracle


if __name__ == "__main__":
    model, acc, oracle = train_reward_model()
    print(f"Reward-model held-out pairwise accuracy: {acc:.3f}")
    print(f"Oracle (true reward) accuracy on same labels: {oracle:.3f} "
          f"<- the noise-limited ceiling")
