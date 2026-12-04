"""High-throughput optimizers, EMA weight averaging, and async data prefetching for distributed LLM training.

Inspired by CS336 leaderboard speed-of-light recipes (NorMuon + cautious WD + param-group hygiene +
Polyak EMA eval + fully-async double-buffered pinned prefetcher with shuffled non-overlapping windows).
Implemented in pure PyTorch with zero external kernel dependencies, compatible with DDP, ZeRO-1
(`ShardedOptimizer`), and FSDP on NVIDIA A100 GPUs and CPU.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from cs336_systems.sharded_optimizer import ShardedOptimizer

logger = logging.getLogger("cs336_systems.optimizers")


def _batched_newton_schulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Batched quintic Newton-Schulz orthogonalization for 3D tensor `(S, r, c)`.

    Uses BF16 Tensor Cores on CUDA (cuBLAS batched GEMM) and FP32 on CPU.
    """
    assert G.ndim == 3, f"Expected 3D tensor (S, r, c), got {tuple(G.shape)}"
    a, b, c = 3.4445, -4.7750, 2.0315
    work_dtype = torch.bfloat16 if G.is_cuda else torch.float32
    X = G.to(work_dtype)
    # Normalize each matrix independently
    norms = X.float().norm(dim=(-2, -1), keepdim=True).clamp(min=eps).to(work_dtype)
    X = X / norms

    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.transpose(-2, -1).contiguous()

    for _ in range(steps):
        A = torch.bmm(X, X.transpose(-2, -1))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)

    if transposed:
        X = X.transpose(-2, -1)
    return X


class NorMuon(torch.optim.Optimizer):
    """NorMuon optimizer for 2D Transformer weight matrices.

    Combines:
    - Nesterov momentum EMA (`momentum`, typically warmed up 0.85 -> 0.95)
    - Batched quintic Newton-Schulz orthogonalization grouped by tensor shape
    - NorMuon per-row 2nd-moment normalization (`beta2=0.95`) preserving Frobenius norm
    - Aspect-ratio RMS scaling `sqrt(max(1.0, rows / cols))`
    - Optional cautious decoupled weight decay (decays only entries where `(update * weight) > 0`)
    """

    def __init__(
        self,
        params,
        lr: float = 8e-3,
        momentum: float = 0.95,
        beta2: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.1,
        cautious_wd: bool = True,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            beta2=beta2,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
            cautious_wd=cautious_wd,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None

        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            beta2 = group["beta2"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            wd = group["weight_decay"]
            cautious_wd = group["cautious_wd"]

            by_shape: dict[tuple[int, ...], list[torch.Tensor]] = defaultdict(list)
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.ndim != 2:
                    raise ValueError(f"NorMuon expects 2D parameters, got shape {tuple(p.shape)}")
                by_shape[tuple(p.shape)].append(p)

            for shape, params in by_shape.items():
                for p in params:
                    st = self.state[p]
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(p)
                        st["v_row"] = torch.zeros(
                            (p.shape[0], 1), device=p.device, dtype=torch.float32
                        )

                bufs = torch.stack([self.state[p]["momentum_buffer"] for p in params])  # (S, r, c)
                grads = torch.stack([p.grad for p in params])  # (S, r, c)
                v_rows = torch.stack([self.state[p]["v_row"] for p in params])  # (S, r, 1)

                bufs.lerp_(grads, 1.0 - beta)
                u = grads.lerp(bufs, beta) if nesterov else bufs
                o = _batched_newton_schulz5(u, steps=ns_steps).float()  # (S, r, c)

                # NorMuon per-row 2nd-moment normalization, preserving each matrix's Frobenius norm
                vnorm = o.norm(dim=(-2, -1), keepdim=True)  # (S, 1, 1)
                v_rows.lerp_(o.mul(o).mean(dim=-1, keepdim=True), 1.0 - beta2)  # (S, r, 1)
                o = o * v_rows.sqrt().add_(1e-10).reciprocal()
                o = o * (vnorm / o.norm(dim=(-2, -1), keepdim=True).add_(1e-10))
                o = o * math.sqrt(max(1.0, shape[-2] / shape[-1]))

                for i, p in enumerate(params):
                    st = self.state[p]
                    st["momentum_buffer"].copy_(bufs[i])
                    st["v_row"].copy_(v_rows[i])
                    upd = o[i].to(p.dtype)
                    if wd > 0.0:
                        if cautious_wd:
                            mask = (upd * p) > 0
                            p.mul_(1.0 - lr * wd * mask.to(p.dtype))
                        else:
                            p.mul_(1.0 - lr * wd)
                    p.add_(upd, alpha=-lr)

        return loss


def build_distributed_optimizers(
    model: nn.Module,
    *,
    optimizer_type: str = "normuon",
    parallel_mode: str = "ddp_zero1",
    learning_rate: float = 3e-4,
    muon_lr: float = 8e-3,
    embed_lr: float | None = None,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    cautious_wd: bool = True,
    use_cuda: bool = False,
) -> list[torch.optim.Optimizer]:
    """Build parameter-hygiene optimizers (`AdamW` or `NorMuon + AdamW`), optionally sharded via ZeRO-1.

    Each param group stores `base_lr` so the LR scheduler multiplies all groups proportionally.
    """
    adamw_kwargs: dict[str, Any] = {
        "betas": betas,
        "eps": eps,
    }
    if use_cuda:
        adamw_kwargs["fused"] = True

    if optimizer_type == "adamw":
        decay_params: list[torch.Tensor] = []
        no_decay_params: list[torch.Tensor] = []
        seen: set[int] = set()
        for p in model.parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if p.ndim >= 2:
                decay_params.append(p)
            else:
                no_decay_params.append(p)

        groups = []
        if decay_params:
            groups.append({"params": decay_params, "lr": learning_rate, "weight_decay": weight_decay})
        if no_decay_params:
            groups.append({"params": no_decay_params, "lr": learning_rate, "weight_decay": 0.0})

        if parallel_mode == "ddp_zero1":
            opt: torch.optim.Optimizer = ShardedOptimizer(groups, torch.optim.AdamW, **adamw_kwargs)
        else:
            opt = torch.optim.AdamW(groups, **adamw_kwargs)

        for g in opt.param_groups:
            g["base_lr"] = g["lr"]
        return [opt]

    if optimizer_type != "normuon":
        raise ValueError(f"Unknown optimizer_type: {optimizer_type!r}. Expected 'normuon' or 'adamw'.")

    # Param-group hygiene for NorMuon:
    # - 2D transformer hidden matrices -> NorMuon (with weight decay)
    # - token_embeddings & lm_head -> fused AdamW (higher embed_lr, weight_decay=0.0)
    # - 1D norms & tiny scalar/head gates -> fused AdamW (learning_rate, weight_decay=0.0)
    muon_params: list[torch.Tensor] = []
    embed_params: list[torch.Tensor] = []
    norm_params: list[torch.Tensor] = []
    seen_ids: set[int] = set()

    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        if "token_embeddings" in name or "lm_head" in name:
            embed_params.append(p)
        elif "_attn_gate" in name or "_attn_scale" in name:
            norm_params.append(p)
        elif p.ndim == 2:
            muon_params.append(p)
        else:
            norm_params.append(p)

    eff_embed_lr = embed_lr if embed_lr is not None else (learning_rate * 2.0)
    adam_groups = []
    if embed_params:
        adam_groups.append({"params": embed_params, "lr": eff_embed_lr, "weight_decay": 0.0})
    if norm_params:
        adam_groups.append({"params": norm_params, "lr": learning_rate, "weight_decay": 0.0})

    optimizers: list[torch.optim.Optimizer] = []
    if muon_params:
        muon_groups = [{"params": muon_params, "lr": muon_lr, "weight_decay": weight_decay}]
        muon_kwargs = {
            "lr": muon_lr,
            "momentum": 0.95,
            "beta2": 0.95,
            "nesterov": True,
            "ns_steps": 5,
            "weight_decay": weight_decay,
            "cautious_wd": cautious_wd,
        }
        if parallel_mode == "ddp_zero1":
            muon_opt: torch.optim.Optimizer = ShardedOptimizer(muon_groups, NorMuon, **muon_kwargs)
        else:
            muon_opt = NorMuon(muon_groups, **muon_kwargs)
        for g in muon_opt.param_groups:
            g["base_lr"] = g["lr"]
        muon_opt._is_muon = True
        optimizers.append(muon_opt)

    if adam_groups:
        if parallel_mode == "ddp_zero1":
            adam_opt: torch.optim.Optimizer = ShardedOptimizer(adam_groups, torch.optim.AdamW, **adamw_kwargs)
        else:
            adam_opt = torch.optim.AdamW(adam_groups, **adamw_kwargs)
        for g in adam_opt.param_groups:
            g["base_lr"] = g["lr"]
        adam_opt._is_muon = False
        optimizers.append(adam_opt)

    return optimizers


class EmaWeights:
    """Polyak EMA weight averaging for validation only (never mutates the training trajectory)."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        seen: set[int] = set()
        self.params: list[torch.Tensor] = []
        for p in model.parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            self.params.append(p)
        self.shadow: list[torch.Tensor] = [p.detach().float().clone() for p in self.params]

    @torch.no_grad()
    def reset_from_model(self) -> None:
        for p, s in zip(self.params, self.shadow):
            s.copy_(p.detach().float())

    @torch.no_grad()
    def update(self) -> None:
        if not self.params:
            return
        alpha = 1.0 - self.decay
        try:
            # Fast fused multi-tensor update when params are already FP32
            if all(p.dtype == torch.float32 for p in self.params):
                torch._foreach_lerp_(self.shadow, self.params, alpha)
                return
        except Exception:
            pass
        for p, s in zip(self.params, self.shadow):
            s.lerp_(p.detach().float(), alpha)

    @contextmanager
    def averaged(self):
        """Temporarily swap EMA shadow weights into the model for evaluation, then restore."""
        backup = [p.detach().clone() for p in self.params]
        try:
            with torch.no_grad():
                for p, s in zip(self.params, self.shadow):
                    p.data.copy_(s.to(p.dtype))
            yield
        finally:
            with torch.no_grad():
                for p, b in zip(self.params, backup):
                    p.data.copy_(b)


class AsyncBatchPrefetcher:
    """Fully-async pinned-memory batch loader with optional shuffled non-overlapping epoch sampling.

    - On CUDA: uses 2 persistent pinned `int32` double-buffers, a background thread, a dedicated CUDA copy
      stream, and per-buffer CUDA events to completely overlap CPU indexing + PCIe H2D with GPU compute.
    - Sampling modes:
      - `shuffled`: permuted non-overlapping `context_length`-strided windows with a random phase offset
        per epoch, sharded across DDP ranks (`rank::world_size`) so every token is seen uniquely.
      - `random`: i.i.d. random window starts with replacement.
    """

    def __init__(
        self,
        dataset: np.ndarray,
        batch_size: int,
        context_length: int,
        device: torch.device,
        *,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
        sampling: str = "shuffled",
    ):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.context_length = int(context_length)
        self.device = device
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.sampling = sampling
        self.is_cuda = device.type == "cuda"

        self._epoch = 0
        self._base_seed = int(seed)
        self._rng = np.random.default_rng(self._base_seed + 1000 * self.rank)
        self._queue: np.ndarray | None = None
        self._qpos = 0

        self._pool: ThreadPoolExecutor | None = None
        self._stream = torch.cuda.Stream(device=device) if self.is_cuda else None
        self._next: tuple[torch.Tensor, torch.Tensor] | None = None

        if self.is_cuda:
            self._pool = ThreadPoolExecutor(max_workers=1)
            self._pin = [
                (
                    torch.empty((self.batch_size, self.context_length), dtype=torch.int32).pin_memory(),
                    torch.empty((self.batch_size, self.context_length), dtype=torch.int32).pin_memory(),
                )
                for _ in range(2)
            ]
            self._evt = [torch.cuda.Event(), torch.cuda.Event()]
            for e in self._evt:
                e.record()
            self._future = self._pool.submit(self._fill, 0)
            self._preload()

    def _refill_shuffled_queue(self) -> None:
        max_start = len(self.dataset) - self.context_length - 1
        # Use synchronized epoch seed across ranks so rank::world_size shards are strictly disjoint
        epoch_rng = np.random.default_rng(self._base_seed + 9973 * self._epoch)
        self._epoch += 1

        if max_start <= self.context_length:
            starts = epoch_rng.integers(0, max(1, max_start), size=(max(self.batch_size * self.world_size * 4, 16),))
            self._queue = starts[self.rank :: self.world_size]
        else:
            off = int(epoch_rng.integers(0, self.context_length))
            grid = np.arange(0, max_start, self.context_length, dtype=np.int64)
            shifted = np.minimum(grid + off, max_start)
            perm = epoch_rng.permutation(shifted)
            rank_slice = perm[self.rank :: self.world_size]
            if len(rank_slice) < self.batch_size:
                rank_slice = perm
            self._queue = rank_slice
        self._qpos = 0

    def _draw_starts(self) -> np.ndarray:
        max_start = len(self.dataset) - self.context_length - 1
        if self.sampling != "shuffled":
            return self._rng.integers(0, max(1, max_start), size=(self.batch_size,))

        if self._queue is None or self._qpos + self.batch_size > len(self._queue):
            self._refill_shuffled_queue()
        assert self._queue is not None
        starts = self._queue[self._qpos : self._qpos + self.batch_size]
        self._qpos += self.batch_size
        return starts

    def _fill(self, buf_idx: int) -> int:
        self._evt[buf_idx].synchronize()
        starts = self._draw_starts()
        idx = starts[:, None] + np.arange(self.context_length, dtype=np.int64)[None, :]
        np.copyto(self._pin[buf_idx][0].numpy(), self.dataset[idx].astype(np.int32, copy=False))
        np.copyto(self._pin[buf_idx][1].numpy(), self.dataset[idx + 1].astype(np.int32, copy=False))
        return buf_idx

    def _preload(self) -> None:
        buf_idx = self._future.result()
        xp, yp = self._pin[buf_idx]
        with torch.cuda.stream(self._stream):
            x = xp.to(self.device, non_blocking=True).long()
            y = yp.to(self.device, non_blocking=True).long()
            self._evt[buf_idx].record(self._stream)
            self._next = (x, y)
        assert self._pool is not None
        self._future = self._pool.submit(self._fill, 1 - buf_idx)

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_cuda:
            starts = self._draw_starts()
            idx = starts[:, None] + np.arange(self.context_length, dtype=np.int64)[None, :]
            x = torch.from_numpy(self.dataset[idx].astype(np.int64)).to(self.device)
            y = torch.from_numpy(self.dataset[idx + 1].astype(np.int64)).to(self.device)
            return x, y

        assert self._stream is not None and self._next is not None
        torch.cuda.current_stream(self.device).wait_stream(self._stream)
        x, y = self._next
        x.record_stream(torch.cuda.current_stream(self.device))
        y.record_stream(torch.cuda.current_stream(self.device))
        self._preload()
        return x, y

    def close(self) -> None:
        if self._pool is not None:
            try:
                self._future.result()
            except Exception:
                pass
            self._pool.shutdown(wait=True)
            self._pool = None
