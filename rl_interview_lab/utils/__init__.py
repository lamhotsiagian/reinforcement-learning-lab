"""Shared utilities: deterministic seeding and lightweight logging helpers."""
from __future__ import annotations

import random
from typing import Optional

import numpy as np


def set_global_seed(seed: int) -> None:
    """Seed every RNG we rely on so a run is bit-for-bit reproducible.

    In interviews, "how do you make an RL experiment reproducible?" is a
    surprisingly common screening question. The honest answer is that you seed
    Python, NumPy, the framework, *and* the environment, and you still expect
    residual nondeterminism from nondeterministic GPU kernels and async envs.
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:  # torch is optional for the classical chapters
        pass


def running_mean(values, window: int = 100):
    """Simple trailing average used to smooth noisy learning curves."""
    values = np.asarray(values, dtype=np.float64)
    if len(values) < window:
        return values.cumsum() / (np.arange(len(values)) + 1)
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")
