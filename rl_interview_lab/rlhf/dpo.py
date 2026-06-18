"""Direct Preference Optimization on a toy contextual bandit (Chapter 11).

DPO (Rafailov et al., 2023) removes the explicit reward model and the RL loop
from RLHF. It shows that the RLHF objective (maximise reward under a KL leash to
a reference policy) has a closed-form optimal policy, and that you can fit the
policy *directly* on preference pairs with a simple classification-style loss:

    L = -log sigmoid( beta * [ (log pi(y_w) - log pi_ref(y_w))
                              - (log pi(y_l) - log pi_ref(y_l)) ] )

The implicit reward is the log-ratio between the trained and reference policies,
scaled by beta. We demonstrate it on a 1-context, K-action bandit where the
"log-probabilities" are simply log-softmax over learnable logits.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


def dpo_loss(
    policy_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    chosen: torch.Tensor,
    rejected: torch.Tensor,
    beta: float = 0.1,
) -> torch.Tensor:
    """The DPO loss for a batch of (chosen, rejected) action indices."""
    logp = F.log_softmax(policy_logits, dim=-1)
    logp_ref = F.log_softmax(ref_logits, dim=-1)

    pi_w = logp.gather(-1, chosen.unsqueeze(-1)).squeeze(-1)
    pi_l = logp.gather(-1, rejected.unsqueeze(-1)).squeeze(-1)
    ref_w = logp_ref.gather(-1, chosen.unsqueeze(-1)).squeeze(-1)
    ref_l = logp_ref.gather(-1, rejected.unsqueeze(-1)).squeeze(-1)

    logits = beta * ((pi_w - ref_w) - (pi_l - ref_l))
    return -F.logsigmoid(logits).mean()


@dataclass
class DPOConfig:
    n_actions: int = 6
    steps: int = 400
    lr: float = 5e-2
    beta: float = 0.1
    seed: int = 0


def train_dpo_bandit(cfg: DPOConfig = DPOConfig()):
    """Run DPO on a synthetic bandit and show the policy concentrates on the
    truly-preferred action while staying anchored to the reference."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    true_reward = torch.tensor(rng.normal(size=cfg.n_actions), dtype=torch.float32)
    best_action = int(torch.argmax(true_reward).item())

    # Reference policy: a frozen, near-uniform prior (the "SFT" model).
    ref_logits = torch.zeros(cfg.n_actions)
    policy_logits = torch.zeros(cfg.n_actions, requires_grad=True)
    opt = torch.optim.Adam([policy_logits], lr=cfg.lr)

    for _ in range(cfg.steps):
        # Sample preference pairs; the higher-true-reward action is "chosen".
        a = torch.tensor(rng.integers(cfg.n_actions, size=256))
        b = torch.tensor(rng.integers(cfg.n_actions, size=256))
        a_better = true_reward[a] > true_reward[b]
        chosen = torch.where(a_better, a, b)
        rejected = torch.where(a_better, b, a)

        loss = dpo_loss(policy_logits.expand(256, -1), ref_logits.expand(256, -1),
                        chosen, rejected, beta=cfg.beta)
        opt.zero_grad()
        loss.backward()
        opt.step()

    final_probs = torch.softmax(policy_logits.detach(), dim=-1).numpy()
    return final_probs, best_action


if __name__ == "__main__":
    probs, best = train_dpo_bandit()
    print(f"DPO policy probs: {np.round(probs, 3)}")
    print(f"truly-best action = {best}, policy's argmax = {int(np.argmax(probs))}")
