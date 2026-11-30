"""Optimizer State Sharding (ZeRO-1 style) wrapper compatible with arbitrary PyTorch optimizers."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn


class ShardedOptimizer(torch.optim.Optimizer):
    """Shards optimizer states across data-parallel ranks and broadcasts updated weights after each step."""

    def __init__(
        self,
        params: Iterable[nn.Parameter] | Iterable[dict[str, Any]],
        optimizer_cls: type[torch.optim.Optimizer],
        **kwargs: Any,
    ):
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.optimizer_cls = optimizer_cls
        self.optimizer_kwargs = dict(kwargs)

        self._param_to_owner: dict[int, int] = {}
        self._owner_params: list[list[nn.Parameter]] = [[] for _ in range(self.world_size)]
        self._rank_numel: list[int] = [0] * self.world_size
        self._local_optimizer: torch.optim.Optimizer | None = None
        # Maps index in self.param_groups -> index in self._local_optimizer.param_groups (or None)
        self._group_map: list[int | None] = []

        super().__init__(params, defaults=dict(kwargs))

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        super().add_param_group(param_group)
        stored_group = self.param_groups[-1]

        local_params: list[nn.Parameter] = []
        for param in stored_group["params"]:
            pid = id(param)
            if pid in self._param_to_owner:
                # Tied weight already assigned to a rank
                continue
            # Deterministic greedy load-balancing by element count across all ranks
            owner = min(range(self.world_size), key=lambda r: self._rank_numel[r])
            self._param_to_owner[pid] = owner
            self._owner_params[owner].append(param)
            self._rank_numel[owner] += param.numel()
            if owner == self.rank:
                local_params.append(param)

        if local_params:
            local_group = {k: v for k, v in stored_group.items() if k != "params"}
            local_group["params"] = local_params
            if self._local_optimizer is None:
                self._local_optimizer = self.optimizer_cls([local_group], **self.optimizer_kwargs)
            else:
                self._local_optimizer.add_param_group(local_group)
            self._group_map.append(len(self._local_optimizer.param_groups) - 1)
        else:
            self._group_map.append(None)

    def _sync_hyperparams_to_local(self) -> None:
        """Propagate LR / weight_decay / etc. updates from outer param_groups to local optimizer."""
        if self._local_optimizer is None:
            return
        for outer_idx, local_idx in enumerate(self._group_map):
            if local_idx is None:
                continue
            outer_group = self.param_groups[outer_idx]
            local_group = self._local_optimizer.param_groups[local_idx]
            for k, v in outer_group.items():
                if k != "params":
                    local_group[k] = v

    def zero_grad(self, set_to_none: bool = True) -> None:
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    if set_to_none:
                        p.grad = None
                    else:
                        p.grad.zero_()

    def step(self, closure: Callable | None = None, **kwargs: Any):
        self._sync_hyperparams_to_local()

        loss = None
        if self._local_optimizer is not None:
            loss = self._local_optimizer.step(closure=closure, **kwargs)
        elif closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._broadcast_parameters()
        return loss

    @torch.no_grad()
    def _broadcast_parameters(self) -> None:
        """Broadcast each rank's updated parameter shard to all other ranks using flat buffers."""
        for owner_rank in range(self.world_size):
            params = self._owner_params[owner_rank]
            if not params:
                continue

            # Group by (device, dtype) so _flatten_dense_tensors is always valid
            buckets: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = defaultdict(list)
            for p in params:
                buckets[(p.device, p.dtype)].append(p.data)

            for (_, _), tensors in buckets.items():
                flat = torch._utils._flatten_dense_tensors(tensors)
                dist.broadcast(flat, src=owner_rank)
                if self.rank != owner_rank:
                    unflattened = torch._utils._unflatten_dense_tensors(flat, tensors)
                    for dst, src in zip(tensors, unflattened):
                        dst.copy_(src)
