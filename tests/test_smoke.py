"""Smoke + correctness tests for rl_interview_lab.

These are deliberately fast (seconds, CPU) so they can run in CI on every push.
They check three things: (1) the environment is a valid MDP, (2) the classical
algorithms actually learn / agree with the planning ground truth, and (3) every
deep-RL component constructs and steps without shape errors. They also pin
reproducibility: same seed => identical results.

Run with:  PYTHONPATH=. pytest -q
"""
from __future__ import annotations

import numpy as np
import pytest


# --------------------------------------------------------------------------- #
# Environment: is GridWorld a valid MDP?
# --------------------------------------------------------------------------- #
def test_transition_probabilities_sum_to_one():
    from rl_interview_lab.envs import GridWorld
    env = GridWorld()
    for s in range(env.n_states):
        for a in range(env.n_actions):
            total = sum(t.prob for t in env.transitions(s, a))
            assert total == pytest.approx(1.0, abs=1e-9)


def test_step_and_reset_contract():
    from rl_interview_lab.envs import GridWorld
    env = GridWorld(seed=0)
    s = env.reset()
    assert 0 <= s < env.n_states
    s2, r, done, info = env.step(1)
    assert 0 <= s2 < env.n_states
    assert isinstance(done, bool) and isinstance(info, dict)


# --------------------------------------------------------------------------- #
# Classical: do the algorithms agree with the planning ground truth?
# --------------------------------------------------------------------------- #
def test_value_and_policy_iteration_agree():
    from rl_interview_lab.envs import GridWorld
    from rl_interview_lab.classical import value_iteration, policy_iteration
    env = GridWorld()
    vi_pi, _, _ = value_iteration(env)
    pi_pi, _, _ = policy_iteration(env)
    assert np.array_equal(vi_pi, pi_pi)


def test_q_learning_learns():
    from rl_interview_lab.envs import GridWorld
    from rl_interview_lab.classical import q_learning
    env = GridWorld()
    _, _, returns = q_learning(env, episodes=3000, seed=0)
    early = np.mean(returns[:200])
    late = np.mean(returns[-200:])
    assert late > early  # learning curve must go up


def test_tabular_reproducibility():
    from rl_interview_lab.envs import GridWorld
    from rl_interview_lab.classical import q_learning
    _, q1, _ = q_learning(GridWorld(), episodes=500, seed=42)
    _, q2, _ = q_learning(GridWorld(), episodes=500, seed=42)
    assert np.allclose(q1, q2)  # same seed => identical Q-table


# --------------------------------------------------------------------------- #
# Deep RL: do the components construct and step (shapes / no crashes)?
# --------------------------------------------------------------------------- #
def test_replay_buffer_shapes():
    from rl_interview_lab.deep.replay_buffer import ReplayBuffer
    buf = ReplayBuffer(capacity=100, obs_dim=4, seed=0)
    for _ in range(50):
        buf.add(np.zeros(4), 1, 0.5, np.ones(4), False)
    batch = buf.sample(16)
    assert batch.obs.shape == (16, 4)
    assert batch.actions.shape == (16,)
    assert len(buf) == 50


def test_networks_forward_shapes():
    import torch
    from rl_interview_lab.deep.networks import MLP, CategoricalPolicy, ValueNetwork
    x = torch.randn(8, 4)
    assert MLP(4, 2)(x).shape == (8, 2)
    assert ValueNetwork(4)(x).shape == (8,)
    a, logp = CategoricalPolicy(4, 2)(x)
    assert a.shape == (8,) and logp.shape == (8,)


def test_dqn_runs_short():
    import torch
    from rl_interview_lab.deep.dqn import DQNAgent, DQNConfig
    torch.manual_seed(0)
    returns = DQNAgent(DQNConfig(total_steps=1500, start_learning=200)).train()
    assert len(returns) > 0


def test_ppo_runs_short():
    import torch
    from rl_interview_lab.deep.ppo import PPOAgent, PPOConfig
    torch.manual_seed(0); np.random.seed(0)
    PPOAgent(PPOConfig(total_steps=2048, rollout_len=1024)).train()  # no crash


# --------------------------------------------------------------------------- #
# RLHF: reward model and DPO sanity
# --------------------------------------------------------------------------- #
def test_reward_model_beats_chance():
    from rl_interview_lab.rlhf import train_reward_model
    _, acc, oracle = train_reward_model()
    assert 0.5 < acc <= oracle + 0.05  # better than chance, at/under noise ceiling


def test_dpo_picks_best_action():
    from rl_interview_lab.rlhf import train_dpo_bandit
    probs, best = train_dpo_bandit()
    assert int(np.argmax(probs)) == best  # policy concentrates on the truly-best arm
