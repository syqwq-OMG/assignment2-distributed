"""Fully-Sharded Data Parallel (FSDP / ZeRO-3) with 2-layer prefetching and mixed-precision support."""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn

from cs336_basics.model import Embedding as BasicsEmbedding
from cs336_basics.model import Linear as BasicsLinear

SHARDABLE_MODULE_TYPES = (BasicsLinear, BasicsEmbedding, nn.Linear, nn.Embedding)


@dataclass
class _ShardedUnit:
    index: int
    name: str
    module: nn.Module
    is_embedding: bool
    orig_shape: tuple[int, ...]
    padded_rows: int
    shard_rows: int
    master_dtype: torch.dtype
    comm_dtype: torch.dtype
    device: torch.device
    shard_data: torch.Tensor
    # In-flight forward/backward all-gather state
    ag_handle: dist.Work | None = None
    ag_output: torch.Tensor | None = None
    ag_list: list[torch.Tensor] | None = None
    # In-flight backward reduce-scatter state
    rs_handle: dist.Work | None = None
    rs_output: torch.Tensor | None = None
    rs_full_buf: torch.Tensor | None = None
    accum_grad: torch.Tensor | None = None
    in_bwd: bool = False


class FSDP(nn.Module):
    """Fully-Sharded Data Parallel container for Linear and Embedding layers.

    Features:
    - Shards Linear and Embedding weights along dim 0 (with automatic padding if not divisible).
    - Keeps small layers (RMSNorm, LayerNorm, biases) replicated and synchronizes their gradients.
    - Prefetches weight all-gathers 2 layers ahead in forward pass (starts layer i after layer i-2 finishes).
    - Frees unsharded weights immediately after forward/backward of each layer.
    - Supports `compute_dtype` (e.g. bf16/fp16): casts shards to `compute_dtype` before all-gather and compute
      while keeping master weights and final gradients in FP32.
    - Uses native `all_gather_into_tensor` / `reduce_scatter_tensor` on NCCL and compatible fallbacks on Gloo.
    """

    def __init__(self, module: nn.Module, compute_dtype: torch.dtype | None = None):
        super().__init__()
        self.module = module
        self.compute_dtype = compute_dtype
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self._use_gloo = dist.get_backend() == "gloo"
        self._sync_enabled = True
        self._in_forward = False

        # Broadcast full initial state from rank 0 before sharding
        with torch.no_grad():
            for p in self.module.parameters():
                dist.broadcast(p.data, src=0)
            for b in self.module.buffers():
                dist.broadcast(b.data, src=0)

        self._units: list[_ShardedUnit] = []
        self._sharded_param_ids: set[int] = set()
        self._replicated_handles: list[tuple[dist.Work, torch.Tensor]] = []

        # Discover shardable modules in forward definition order
        for mod_name, mod in self.module.named_modules():
            if not isinstance(mod, SHARDABLE_MODULE_TYPES):
                continue
            weight = mod.weight
            if id(weight) in self._sharded_param_ids:
                continue

            orig_shape = tuple(weight.shape)
            orig_rows = orig_shape[0]
            shard_rows = math.ceil(orig_rows / self.world_size)
            padded_rows = shard_rows * self.world_size
            master_dtype = weight.dtype
            comm_dtype = compute_dtype if compute_dtype is not None else master_dtype
            device = weight.device

            with torch.no_grad():
                full_w = weight.data
                if padded_rows > orig_rows:
                    pad_shape = (padded_rows - orig_rows,) + orig_shape[1:]
                    full_w = torch.cat([full_w, torch.zeros(pad_shape, dtype=master_dtype, device=device)], dim=0)
                start = self.rank * shard_rows
                end = start + shard_rows
                local_shard = full_w[start:end].contiguous().clone()

            # Replace parameter data in-place with FP32 local shard so optimizer sees only the shard
            weight.data = local_shard
            self._sharded_param_ids.add(id(weight))

            unit = _ShardedUnit(
                index=len(self._units),
                name=mod_name,
                module=mod,
                is_embedding=isinstance(mod, (BasicsEmbedding, nn.Embedding)),
                orig_shape=orig_shape,
                padded_rows=padded_rows,
                shard_rows=shard_rows,
                master_dtype=master_dtype,
                comm_dtype=comm_dtype,
                device=device,
                shard_data=local_shard,
            )
            self._units.append(unit)

        # Register hooks on sharded units
        for unit in self._units:
            self._register_sharded_hooks(unit)

        # Register all-reduce hooks on all remaining (replicated) parameters (e.g., RMSNorm, biases)
        seen_rep: set[int] = set()
        for param in self.module.parameters():
            pid = id(param)
            if pid in self._sharded_param_ids or pid in seen_rep or not param.requires_grad:
                continue
            seen_rep.add(pid)
            param.register_post_accumulate_grad_hook(self._make_replicated_grad_hook())

    def _start_all_gather(self, unit: _ShardedUnit) -> None:
        if unit.ag_handle is not None or unit.ag_output is not None:
            return
        # Ensure shard_data tracks any optimizer updates
        shard_comm = unit.shard_data.to(unit.comm_dtype).contiguous()
        padded_shape = (unit.padded_rows,) + unit.orig_shape[1:]
        if self._use_gloo:
            unit.ag_list = [torch.empty_like(shard_comm) for _ in range(self.world_size)]
            unit.ag_handle = dist.all_gather(unit.ag_list, shard_comm, async_op=True)
        else:
            unit.ag_output = torch.empty(padded_shape, dtype=unit.comm_dtype, device=unit.device)
            unit.ag_handle = dist.all_gather_into_tensor(unit.ag_output, shard_comm, async_op=True)

    def _wait_all_gather(self, unit: _ShardedUnit) -> torch.Tensor:
        if unit.ag_handle is None and unit.ag_output is None:
            self._start_all_gather(unit)
        if unit.ag_handle is not None:
            unit.ag_handle.wait()
            unit.ag_handle = None
        if self._use_gloo:
            assert unit.ag_list is not None
            full = torch.cat(unit.ag_list, dim=0)
            unit.ag_list = None
        else:
            assert unit.ag_output is not None
            full = unit.ag_output
            unit.ag_output = None
        if unit.padded_rows > unit.orig_shape[0]:
            full = full[: unit.orig_shape[0]]
        return full

    def _start_reduce_scatter(self, unit: _ShardedUnit, full_grad: torch.Tensor) -> None:
        grad_comm = full_grad.to(unit.comm_dtype).contiguous()
        if unit.padded_rows > unit.orig_shape[0]:
            pad_shape = (unit.padded_rows - unit.orig_shape[0],) + unit.orig_shape[1:]
            grad_comm = torch.cat([grad_comm, torch.zeros(pad_shape, dtype=unit.comm_dtype, device=unit.device)], dim=0)

        if self._use_gloo:
            unit.rs_full_buf = grad_comm
            unit.rs_handle = dist.all_reduce(unit.rs_full_buf, op=dist.ReduceOp.SUM, async_op=True)
        else:
            shard_shape = (unit.shard_rows,) + unit.orig_shape[1:]
            unit.rs_output = torch.empty(shard_shape, dtype=unit.comm_dtype, device=unit.device)
            unit.rs_handle = dist.reduce_scatter_tensor(
                unit.rs_output, grad_comm, op=dist.ReduceOp.SUM, async_op=True
            )

    def _register_sharded_hooks(self, unit: _ShardedUnit) -> None:
        mod = unit.module
        idx = unit.index
        num_units = len(self._units)

        def fwd_pre_hook(m, inp):
            # Only refresh shard_data when parameter currently holds the local shard (not during AC recompute after bwd_pre_hook)
            if m.weight.data.shape == unit.shard_data.shape:
                unit.shard_data = m.weight.data
            if m.weight.data.shape != unit.orig_shape:
                full_w = self._wait_all_gather(unit)
                m.weight.data = full_w

        def fwd_post_hook(m, inp, out):
            # Keep gathered weight if bwd_pre_hook already expanded it for imminent backward under activation checkpointing
            if not unit.in_bwd:
                m.weight.data = unit.shard_data
            # For Embedding, attach a Tensor backward hook on `out` instead of module full_backward_pre_hook
            # because Embedding's input (token_ids) does not require grad, avoiding PyTorch's UserWarning.
            if unit.is_embedding and isinstance(out, torch.Tensor) and out.requires_grad:

                def _emb_out_grad_hook(grad):
                    unit.in_bwd = True
                    m.weight.data = torch.empty(unit.orig_shape, dtype=unit.comm_dtype, device=unit.device)
                    m.weight.grad = None
                    return grad

                out.register_hook(_emb_out_grad_hook)
            # Prefetch layer two ahead (i + 2) only during the real forward pass (not during AC recomputation)
            if self._in_forward and idx + 2 < num_units:
                self._start_all_gather(self._units[idx + 2])

        def bwd_pre_hook(m, grad_output):
            unit.in_bwd = True
            # Prefetch previous layer's weight for upcoming backward step
            if idx - 1 >= 0 and not self._units[idx - 1].is_embedding:
                self._start_all_gather(self._units[idx - 1])

            if m.weight.data.shape != unit.orig_shape:
                full_w = self._wait_all_gather(unit)
                m.weight.data = full_w
            m.weight.grad = None

        def grad_post_hook(param: torch.Tensor):
            unit.in_bwd = False
            full_grad = param.grad
            # Restore FP32 shard and free temporary full weight immediately
            param.data = unit.shard_data
            param.grad = None

            if full_grad is None:
                return

            if not self._sync_enabled:
                self._start_reduce_scatter(unit, full_grad)
                self._finish_unit_reduce_scatter(unit, accumulate=True)
            else:
                self._start_reduce_scatter(unit, full_grad)

        mod.register_forward_pre_hook(fwd_pre_hook)
        mod.register_forward_hook(fwd_post_hook)
        if not unit.is_embedding:
            mod.register_full_backward_pre_hook(bwd_pre_hook)
        mod.weight.register_post_accumulate_grad_hook(grad_post_hook)

    def _finish_unit_reduce_scatter(self, unit: _ShardedUnit, accumulate: bool = False) -> None:
        if unit.rs_handle is not None:
            unit.rs_handle.wait()
            unit.rs_handle = None

        if self._use_gloo:
            if unit.rs_full_buf is None:
                return
            start = self.rank * unit.shard_rows
            end = start + unit.shard_rows
            shard_grad = unit.rs_full_buf[start:end].to(unit.master_dtype).div_(self.world_size).contiguous()
            unit.rs_full_buf = None
        else:
            if unit.rs_output is None:
                return
            shard_grad = unit.rs_output.to(unit.master_dtype).div_(self.world_size).contiguous()
            unit.rs_output = None

        if accumulate:
            if unit.accum_grad is None:
                unit.accum_grad = shard_grad
            else:
                unit.accum_grad.add_(shard_grad)
        else:
            if unit.accum_grad is not None:
                unit.accum_grad.add_(shard_grad)
                unit.module.weight.grad = unit.accum_grad
                unit.accum_grad = None
            else:
                unit.module.weight.grad = shard_grad

    def _make_replicated_grad_hook(self):
        def _hook(param: torch.Tensor) -> None:
            if not self._sync_enabled or param.grad is None:
                return
            handle = dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, async_op=True)
            self._replicated_handles.append((handle, param.grad))

        return _hook

    @contextmanager
    def no_sync(self):
        """Context manager for gradient accumulation micro-steps."""
        prev = self._sync_enabled
        self._sync_enabled = False
        try:
            yield
        finally:
            self._sync_enabled = prev

    def forward(self, *inputs, **kwargs):
        # Start gathering layer 0 ahead of forward; layer 1 starts when needed; layer i+2 starts after layer i finishes
        self._in_forward = True
        try:
            if len(self._units) > 0:
                if self._units[0].module.weight.data.shape == self._units[0].shard_data.shape:
                    self._units[0].shard_data = self._units[0].module.weight.data
                self._start_all_gather(self._units[0])
            return self.module(*inputs, **kwargs)
        finally:
            self._in_forward = False

    def finish_gradient_synchronization(self) -> None:
        """Wait for all pending reduce-scatters and replicated all-reduces, setting FP32 sharded gradients."""
        for unit in self._units:
            # Ensure any lingering prefetch handles are cleaned up
            if unit.ag_handle is not None:
                unit.ag_handle.wait()
                unit.ag_handle = None
                unit.ag_output = None
                unit.ag_list = None
            self._finish_unit_reduce_scatter(unit, accumulate=False)

        for handle, grad in self._replicated_handles:
            handle.wait()
            grad.div_(self.world_size)
        self._replicated_handles.clear()

    @torch.no_grad()
    def gather_full_params(self) -> dict[str, torch.Tensor]:
        """All-gather all sharded parameters into full unsharded FP32 tensors."""
        unit_by_param_id = {id(u.module.weight): u for u in self._units}
        full_state: dict[str, torch.Tensor] = {}

        for name, param in self.module.named_parameters():
            pid = id(param)
            if pid in unit_by_param_id:
                unit = unit_by_param_id[pid]
                shard = param.data.contiguous()
                if self._use_gloo:
                    gathered = [torch.empty_like(shard) for _ in range(self.world_size)]
                    dist.all_gather(gathered, shard)
                    full = torch.cat(gathered, dim=0)
                else:
                    padded_shape = (unit.padded_rows,) + unit.orig_shape[1:]
                    full = torch.empty(padded_shape, dtype=shard.dtype, device=shard.device)
                    dist.all_gather_into_tensor(full, shard)
                if unit.padded_rows > unit.orig_shape[0]:
                    full = full[: unit.orig_shape[0]]
                full_state[name] = full.clone()
            else:
                full_state[name] = param.data.clone()

        return full_state
