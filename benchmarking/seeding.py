"""Deterministic per-task seeding utilities for reproducible benchmarking."""

from __future__ import annotations

import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Reset Python, NumPy, PyTorch CPU/CUDA RNGs and enable deterministic cuDNN."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        # Disable auto-tuner variance without forcing 16x-slower dilated-Conv1d fallbacks.
        torch.backends.cudnn.benchmark = False


def make_generator(seed: int) -> torch.Generator:
    """Create an isolated CPU torch.Generator seeded for DataLoader shuffling."""
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    return gen
