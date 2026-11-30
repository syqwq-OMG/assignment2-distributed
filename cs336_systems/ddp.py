"""Distributed Data Parallel (DDP) containers with communication-computation overlap and bucketing."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
import torch.distributed as dist
import torch.nn as nn


def _broadcast_module_state(module: nn.Module, src: int = 0) -> None:
    """Broadcast all parameters and buffers from rank `src` so every rank starts identically."""
    with torch.no_grad():
        for param in module.parameters():
            dist.broadcast(param.data, src=src)
        for buf in module.buffers():
            dist.broadcast(buf.data, src=src)


class DDPIndividualParameters(nn.Module):
    """DDP wrapper that asynchronously all-reduces each parameter's gradient as soon as it is ready."""

    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module
        self.world_size = dist.get_world_size()
        self._sync_enabled = True
        self._pending_handles: list[tuple[dist.Work, torch.Tensor]] = []

        _broadcast_module_state(self.module, src=0)

        seen_param_ids: set[int] = set()
        for param in self.module.parameters():
            if not param.requires_grad or id(param) in seen_param_ids:
                continue
            seen_param_ids.add(id(param))
            param.register_post_accumulate_grad_hook(self._make_grad_hook())

    def _make_grad_hook(self):
        def _hook(param: torch.Tensor) -> None:
            if not self._sync_enabled or param.grad is None:
                return
            handle = dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, async_op=True)
            self._pending_handles.append((handle, param.grad))

        return _hook

    @contextmanager
    def no_sync(self):
        """Disable gradient synchronization during intermediate gradient accumulation micro-steps."""
        prev = self._sync_enabled
        self._sync_enabled = False
        try:
            yield
        finally:
            self._sync_enabled = prev

    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)

    def finish_gradient_synchronization(self) -> None:
        """Wait for all in-flight gradient all-reduces and average gradients across ranks."""
        for handle, grad in self._pending_handles:
            handle.wait()
            grad.div_(self.world_size)
        self._pending_handles.clear()


@dataclass
class _GradBucket:
    params: list[nn.Parameter]
    dtype: torch.dtype
    device: torch.device
    ready_count: int = 0
    handle: dist.Work | None = None
    flat_buffer: torch.Tensor | None = None
    active_grads: list[torch.Tensor] = field(default_factory=list)


class DDPBucketed(nn.Module):
    """DDP wrapper that packs gradients into reverse-order buckets and overlaps all-reduce with backward."""

    def __init__(self, module: nn.Module, bucket_size_mb: float = 25.0):
        super().__init__()
        self.module = module
        self.world_size = dist.get_world_size()
        self.bucket_size_bytes = max(1, int(bucket_size_mb * 1024 * 1024))
        self._sync_enabled = True

        _broadcast_module_state(self.module, src=0)

        # Deduplicate parameters and reverse to match backward pass completion order
        unique_params: list[nn.Parameter] = []
        seen_param_ids: set[int] = set()
        for param in self.module.parameters():
            if param.requires_grad and id(param) not in seen_param_ids:
                seen_param_ids.add(id(param))
                unique_params.append(param)

        self._buckets: list[_GradBucket] = []
        self._param_to_bucket: dict[int, _GradBucket] = {}

        cur_params: list[nn.Parameter] = []
        cur_bytes = 0
        cur_dtype: torch.dtype | None = None
        cur_device: torch.device | None = None

        for param in reversed(unique_params):
            param_bytes = param.numel() * param.element_size()
            if cur_params and (
                cur_bytes + param_bytes > self.bucket_size_bytes
                or param.dtype != cur_dtype
                or param.device != cur_device
            ):
                self._finalize_bucket(cur_params, cur_dtype, cur_device)
                cur_params = []
                cur_bytes = 0

            cur_params.append(param)
            cur_bytes += param_bytes
            cur_dtype = param.dtype
            cur_device = param.device

        if cur_params:
            self._finalize_bucket(cur_params, cur_dtype, cur_device)

        for param in unique_params:
            param.register_post_accumulate_grad_hook(self._make_grad_hook())

    def _finalize_bucket(
        self,
        params: list[nn.Parameter],
        dtype: torch.dtype | None,
        device: torch.device | None,
    ) -> None:
        assert dtype is not None and device is not None
        bucket = _GradBucket(params=params, dtype=dtype, device=device)
        self._buckets.append(bucket)
        for p in params:
            self._param_to_bucket[id(p)] = bucket

    def _launch_bucket(self, bucket: _GradBucket) -> None:
        grads = [p.grad for p in bucket.params if p.grad is not None]
        if not grads:
            return
        flat_buf = torch._utils._flatten_dense_tensors(grads)
        bucket.active_grads = grads
        bucket.flat_buffer = flat_buf
        bucket.handle = dist.all_reduce(flat_buf, op=dist.ReduceOp.SUM, async_op=True)

    def _make_grad_hook(self):
        def _hook(param: torch.Tensor) -> None:
            if not self._sync_enabled:
                return
            bucket = self._param_to_bucket[id(param)]
            bucket.ready_count += 1
            if bucket.ready_count == len(bucket.params):
                self._launch_bucket(bucket)

        return _hook

    @contextmanager
    def no_sync(self):
        """Disable gradient synchronization during intermediate gradient accumulation micro-steps."""
        prev = self._sync_enabled
        self._sync_enabled = False
        try:
            yield
        finally:
            self._sync_enabled = prev

    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)

    def finish_gradient_synchronization(self) -> None:
        """Flush any partially ready buckets, wait on all async handles, average, and unflatten grads."""
        # Launch any bucket that has some (but not all) parameters with grads (e.g., unused params)
        for bucket in self._buckets:
            if bucket.handle is None and bucket.ready_count > 0:
                self._launch_bucket(bucket)

        for bucket in self._buckets:
            if bucket.handle is not None and bucket.flat_buffer is not None:
                bucket.handle.wait()
                bucket.flat_buffer.div_(self.world_size)
                unflattened = torch._utils._unflatten_dense_tensors(bucket.flat_buffer, bucket.active_grads)
                for grad, synced in zip(bucket.active_grads, unflattened):
                    grad.copy_(synced)
            bucket.ready_count = 0
            bucket.handle = None
            bucket.flat_buffer = None
            bucket.active_grads = []
