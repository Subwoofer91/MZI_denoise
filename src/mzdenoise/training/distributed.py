"""Distributed training helpers for torchrun/DDP."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel


@dataclass(frozen=True)
class DistributedContext:
    enabled: bool
    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    backend: str

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return int(value) if value is not None and value != "" else default


def init_distributed(config: dict[str, Any], *, requested_device: str = "auto") -> DistributedContext:
    """Initialize DDP from torchrun environment variables when requested."""

    distributed_cfg = config.get("distributed", {})
    enabled_cfg = str(distributed_cfg.get("enabled", "auto")).lower()
    world_size = _env_int("WORLD_SIZE", 1)
    rank = _env_int("RANK", 0)
    local_rank = _env_int("LOCAL_RANK", 0)
    enabled = enabled_cfg in {"true", "1", "yes", "on"} or (
        enabled_cfg == "auto" and world_size > 1
    )

    if requested_device != "auto" and requested_device != "cuda" and not requested_device.startswith("cuda"):
        device = torch.device(requested_device)
        enabled = False
    elif torch.cuda.is_available():
        if enabled:
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        enabled = False

    backend = str(distributed_cfg.get("backend", "nccl" if device.type == "cuda" else "gloo"))
    if enabled and not dist.is_initialized():
        dist.init_process_group(
            backend=backend,
            init_method=str(distributed_cfg.get("init_method", "env://")),
        )
        world_size = dist.get_world_size()
        rank = dist.get_rank()

    return DistributedContext(
        enabled=enabled,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=device,
        backend=backend,
    )


def wrap_ddp(model: nn.Module, context: DistributedContext, config: dict[str, Any]) -> nn.Module:
    if not context.enabled:
        return model
    ddp_cfg = config.get("distributed", {})
    return DistributedDataParallel(
        model,
        device_ids=[context.local_rank] if context.device.type == "cuda" else None,
        output_device=context.local_rank if context.device.type == "cuda" else None,
        find_unused_parameters=bool(ddp_cfg.get("find_unused_parameters", True)),
        gradient_as_bucket_view=bool(ddp_cfg.get("gradient_as_bucket_view", True)),
        broadcast_buffers=bool(ddp_cfg.get("broadcast_buffers", False)),
    )


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, DistributedDataParallel) else model


def reduce_sum(value: torch.Tensor, context: DistributedContext) -> torch.Tensor:
    if context.enabled:
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
    return value


def barrier(context: DistributedContext) -> None:
    if context.enabled:
        dist.barrier()


def cleanup_distributed(context: DistributedContext) -> None:
    if context.enabled and dist.is_initialized():
        dist.destroy_process_group()


def broadcast_object(value: object, context: DistributedContext, *, src: int = 0) -> object:
    if not context.enabled:
        return value
    payload = [value]
    dist.broadcast_object_list(payload, src=src)
    return payload[0]
