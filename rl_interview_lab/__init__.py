"""rl_interview_lab — a progressive reinforcement-learning teaching library.

The package is the single runnable code companion to *The AI Engineer's
Reinforcement Learning Interview Guide*. Each chapter of the book explains one
module here:

    Chapter 01  envs.gridworld            The MDP every other chapter reuses
    Chapter 02  classical.dynamic_programming   Policy / value iteration
    Chapter 03  classical.monte_carlo     First-visit MC prediction & control
    Chapter 04  classical.td_control      Q-learning & SARSA (on/off-policy TD)
    Chapter 05  deep.dqn                  Deep Q-Network (replay + target net)
    Chapter 06  deep.reinforce            Monte-Carlo policy gradient
    Chapter 07  deep.a2c                  Advantage Actor-Critic
    Chapter 08  deep.ppo                  Proximal Policy Optimization (clipped)
    Chapter 09  games.selfplay            Self-play tabular agent (tic-tac-toe)
    Chapter 10  sim2real.domain_randomization   Robustness via randomized dynamics
    Chapter 11  rlhf.reward_model / rlhf.dpo    Preference learning & DPO
    Chapter 12  marl.independent_q        Independent Q-learners (MARL baseline)

Design goals: every module runs on a laptop CPU in seconds-to-minutes, has no
hidden global state, and is written the way you would defend it in a senior
interview rather than the way you would golf it for a gist.
"""

__version__ = "1.0.0"
__author__ = "AI Engineering Insider"
__all__ = ["envs", "classical", "deep", "games", "sim2real", "rlhf", "marl", "utils"]
