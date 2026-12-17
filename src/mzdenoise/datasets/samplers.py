"""Sampling helpers for manifest datasets."""

from __future__ import annotations

from collections import Counter
from typing import Any

import torch
from torch.utils.data import WeightedRandomSampler


def balanced_noise_sampler(rows: list[dict[str, Any]], *, generator: torch.Generator | None = None):
    """Build a sampler that balances rows by ``noise_group``."""

    groups = [str(row.get("noise_group", "")) for row in rows]
    counts = Counter(groups)
    weights = torch.tensor([1.0 / max(counts[group], 1) for group in groups], dtype=torch.double)
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True, generator=generator)
