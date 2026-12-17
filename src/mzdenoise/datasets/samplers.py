"""Sampling helpers for manifest datasets."""

from __future__ import annotations

from collections import Counter
import math
from typing import Any, Iterator

import torch
from torch.utils.data import Sampler, WeightedRandomSampler


class DistributedWeightedSampler(Sampler[int]):
    """Weighted replacement sampler sharded across DDP ranks."""

    def __init__(
        self,
        weights: torch.Tensor,
        *,
        num_replicas: int,
        rank: int,
        replacement: bool = True,
        seed: int = 0,
        drop_last: bool = False,
    ) -> None:
        if weights.ndim != 1 or weights.numel() == 0:
            raise ValueError("weights must be a non-empty 1D tensor")
        if float(weights.sum()) <= 0.0:
            raise ValueError("sampler weights must have a positive sum")
        self.weights = weights.double()
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.replacement = bool(replacement)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0
        if self.drop_last:
            self.num_samples = len(self.weights) // self.num_replicas
        else:
            self.num_samples = int(math.ceil(len(self.weights) / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        if self.replacement:
            indices = torch.multinomial(
                self.weights,
                self.total_size,
                replacement=True,
                generator=generator,
            ).tolist()
        else:
            indices = torch.randperm(len(self.weights), generator=generator).tolist()
            if len(indices) < self.total_size:
                indices.extend(indices[: self.total_size - len(indices)])
            else:
                indices = indices[: self.total_size]
        rank_indices = indices[self.rank : self.total_size : self.num_replicas]
        return iter(rank_indices)

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)


def _sampling_config_for_epoch(
    phase_config: dict[str, Any],
    epoch_index: int,
) -> dict[str, Any] | None:
    schedule = phase_config.get("noise_sampling_schedule")
    if isinstance(schedule, list):
        for item in schedule:
            if not isinstance(item, dict):
                continue
            start = int(item.get("epoch_start", 0))
            end = int(item.get("epoch_end", start))
            if start <= epoch_index <= end:
                if item.get("original_distribution", False):
                    return None
                return {
                    key: value
                    for key, value in item.items()
                    if key not in {"epoch_start", "epoch_end"}
                }
    direct = phase_config.get("noise_sampling")
    return direct if isinstance(direct, dict) else None


def noise_group_weights(
    rows: list[dict[str, Any]],
    sampling: dict[str, Any],
) -> torch.Tensor | None:
    """Return per-row weights that approximate requested noise-group ratios."""

    ratios = {
        str(group): float(value)
        for group, value in sampling.items()
        if group != "original_distribution" and float(value) > 0.0
    }
    if not ratios:
        return None
    groups = [str(row.get("noise_group", "")) for row in rows]
    counts = Counter(groups)
    weights = torch.zeros(len(rows), dtype=torch.double)
    for index, group in enumerate(groups):
        ratio = ratios.get(group, 0.0)
        if ratio > 0.0:
            weights[index] = ratio / max(counts[group], 1)
    if float(weights.sum()) <= 0.0:
        return None
    return weights


def balanced_noise_sampler(
    rows: list[dict[str, Any]],
    *,
    generator: torch.Generator | None = None,
):
    """Build a sampler that balances rows by ``noise_group``."""

    groups = [str(row.get("noise_group", "")) for row in rows]
    counts = Counter(groups)
    weights = torch.tensor([1.0 / max(counts[group], 1) for group in groups], dtype=torch.double)
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True, generator=generator)


def build_noise_group_sampler(
    rows: list[dict[str, Any]],
    *,
    phase_config: dict[str, Any],
    distributed_context: Any,
    seed: int,
    epoch_index: int,
    drop_last: bool = False,
):
    sampler_config = phase_config.get("sampler", {})
    if not isinstance(sampler_config, dict):
        sampler_config = {}
    sampling = _sampling_config_for_epoch(phase_config, epoch_index)
    if sampling is None and not sampler_config.get("balanced", False):
        return None

    if sampling is None:
        weights = noise_group_weights(rows, {group: 1.0 for group in Counter(row.get("noise_group", "") for row in rows)})
    else:
        weights = noise_group_weights(rows, sampling)
    if weights is None:
        return None

    replacement = bool(sampler_config.get("replacement", True))
    if getattr(distributed_context, "enabled", False):
        return DistributedWeightedSampler(
            weights,
            num_replicas=int(distributed_context.world_size),
            rank=int(distributed_context.rank),
            replacement=replacement,
            seed=seed,
            drop_last=drop_last,
        )

    generator = torch.Generator()
    generator.manual_seed(seed + epoch_index)
    return WeightedRandomSampler(
        weights,
        num_samples=len(weights),
        replacement=replacement,
        generator=generator,
    )
