"""Sampling helpers for manifest datasets."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import torch
from torch.utils.data import WeightedRandomSampler


def noise_group_weights(rows: list[dict[str, Any]], sampling: dict[str, float]) -> torch.Tensor:
    """Distribute each group's requested mass uniformly over its training windows."""
    groups = [row["noise_group"] for row in rows]
    counts = Counter(groups)
    if not sampling or not math.isclose(sum(sampling.values()), 1.0):
        raise ValueError("Noise-group probabilities must sum to one")
    for key, value in sampling.items():
        if value < 0 or (value > 0 and key not in counts):
            raise ValueError(f"Invalid or missing sampling group {key!r}: {value}")
    return torch.tensor(
        [sampling.get(group, 0.0) / counts[group] for group in groups], dtype=torch.double
    )


def build_noise_group_sampler(rows, phase_config, seed: int, epoch_index: int):
    """Draw len(rows) windows with replacement. Epoch indices restart at each phase."""
    weights = noise_group_weights(rows, phase_config["noise_sampling"])
    generator = torch.Generator().manual_seed(seed + epoch_index)
    return WeightedRandomSampler(weights, len(rows), replacement=True, generator=generator)
