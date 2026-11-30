#!/usr/bin/env python3
"""Distributed LLM pretraining script on OpenWebText for Assignment 3 (15 points).

Supports:
- Model presets: `xl_gpt2`, `xl_cs336`, `2.7b`, `medium`, `small`, `tiny` + CLI overrides
- Parallelism modes: `fsdp` (ZeRO-3 + BF16 comm + 2-layer prefetch), `ddp_zero1` (Bucketed DDP + ShardedOptimizer),
  `ddp_bucketed`, `ddp_individual`
- Optimizations: FlashAttention-2 (Triton or PyTorch SDPA), Chunked Linear+CrossEntropy, BF16 mixed precision + TF32,
  `torch.compile`, block/half activation checkpointing, gradient accumulation with `no_sync()`
- Wall-clock budgeted training (`--max_time_hours 8.0`) with time-aware WSD or Cosine LR schedule
- Exact validation over fixed `256` sequences x `4096` tokens (~1M tokens), logging validation shape, validation loss,
  and rolling average of the last 8 validation losses
- Detailed structured file logging (`train.log` + `metrics.jsonl`) and WandB integration (`wandb_config.py`)
- NUMA-aware CPU affinity binding matching `doc/topo-table.md`

Launch examples:
    # Recommended 2-GPU run (NV12 same NUMA node):
    CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 scripts/train_distributed.py \
        --data_dir data/owt --model_size xl_gpt2 --parallel_mode fsdp --dtype bf16 \
        --max_time_hours 8.0 --use_wandb --wandb_run_name xl-fsdp-2gpu

    # Local CPU smoke test (synthetic data, 2 processes via gloo):
    python scripts/train_distributed.py --nproc 2 --synthetic_data --model_size tiny \
        --context_length 64 --num_valid_seqs 8 --micro_batch_size 2 --max_iters 10 --eval_interval 5
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import math
import os
import time
from collections import deque
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from cs336_basics.model import BasicsTransformerLM
from cs336_basics.optimizer import get_cosine_lr
from cs336_systems.ddp import DDPBucketed, DDPIndividualParameters
from cs336_systems.fsdp import FSDP
from cs336_systems.fused_ops import ChunkedLMHead, optimize_transformer_lm
from cs336_systems.sharded_optimizer import ShardedOptimizer
from cs336_systems.wandb_config import (
    add_wandb_args,
    finish_wandb,
    init_wandb,
    log_training_metrics,
    log_validation_metrics,
)

# Model presets covering assignment3.md (xl ~1.5B, 2.7B) and cs336_assignment2_systems.pdf Table 1
MODEL_PRESETS: dict[str, dict[str, int]] = {
    "tiny": {"d_model": 128, "d_ff": 256, "num_layers": 2, "num_heads": 4},
    "small": {"d_model": 768, "d_ff": 3072, "num_layers": 12, "num_heads": 12},
    "medium": {"d_model": 1024, "d_ff": 4096, "num_layers": 24, "num_heads": 16},
    "large": {"d_model": 1280, "d_ff": 5120, "num_layers": 36, "num_heads": 20},
    # GPT-2 XL dimensions from assignment3.md (SwiGLU d_ff scaled to ~1.5B-2.0B)
    "xl_gpt2": {"d_model": 1600, "d_ff": 4352, "num_layers": 48, "num_heads": 25},
    # Exact CS336 PDF Table 1 xl dimensions
    "xl_cs336": {"d_model": 2560, "d_ff": 10240, "num_layers": 32, "num_heads": 32},
    # SwiGLU ~2.5B-2.7B configuration matching assignment3.md 2.7B
    "2.7b": {"d_model": 2560, "d_ff": 6912, "num_layers": 32, "num_heads": 32},
}

# NUMA CPU affinity table from doc/topo-table.md (Linux only)
NUMA_CPU_CORES = {
    0: list(range(0, 32)) + list(range(64, 96)),  # GPU 0-3
    1: list(range(32, 64)) + list(range(96, 128)),  # GPU 4-7
}


def bind_numa_affinity(local_rank: int) -> None:
    """Bind CPU affinity to the GPU's NUMA node according to doc/topo-table.md (Linux only)."""
    if not hasattr(os, "sched_setaffinity"):
        return
    try:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if visible:
            gpu_ids = [int(x.strip()) for x in visible.split(",") if x.strip().isdigit()]
            phys_gpu = gpu_ids[local_rank] if local_rank < len(gpu_ids) else local_rank
        else:
            phys_gpu = local_rank
        numa_node = 0 if phys_gpu < 4 else 1
        avail = os.sched_getaffinity(0)
        target = [c for c in NUMA_CPU_CORES[numa_node] if c in avail]
        if target:
            os.sched_setaffinity(0, target)
    except Exception:
        pass


def setup_logging(output_dir: Path, rank: int) -> logging.Logger:
    logger = logging.getLogger("train_distributed")
    logger.setLevel(logging.INFO if rank == 0 else logging.WARNING)
    logger.propagate = False
    logger.handlers.clear()

    fmt = logging.Formatter("[%(asctime)s][Rank %(rank)s][%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    class _RankFilter(logging.Filter):
        def filter(self, record):
            record.rank = rank
            return True

    logger.addFilter(_RankFilter())

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(output_dir / "train.log", mode="a", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


def get_lr_schedule(
    step: int,
    elapsed_seconds: float,
    args: argparse.Namespace,
) -> float:
    """Compute LR using either step-based cosine or time-aware Warmup-Stable-Decay (WSD) for 8h budget."""
    max_lr = args.learning_rate
    min_lr = args.min_learning_rate

    if step < args.warmup_iters:
        return max_lr * (step + 1) / max(1, args.warmup_iters)

    if args.lr_schedule == "wsd_time" and args.max_time_hours > 0:
        total_sec = args.max_time_hours * 3600.0
        decay_start = total_sec * (1.0 - args.decay_fraction)
        if elapsed_seconds < decay_start:
            return max_lr
        progress = min(1.0, (elapsed_seconds - decay_start) / max(1e-6, total_sec - decay_start))
        coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr + coeff * (max_lr - min_lr)

    if args.lr_schedule == "cosine_time" and args.max_time_hours > 0:
        total_sec = args.max_time_hours * 3600.0
        progress = min(1.0, elapsed_seconds / max(1e-6, total_sec))
        coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr + coeff * (max_lr - min_lr)

    return get_cosine_lr(
        it=step,
        max_learning_rate=max_lr,
        min_learning_rate=min_lr,
        warmup_iters=args.warmup_iters,
        cosine_cycle_iters=args.max_iters,
    )


def build_optimizer_param_groups(model: torch.nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    """Apply decoupled weight decay only to 2D+ weight tensors (not 1D norms/biases)."""
    decay_params = []
    no_decay_params = []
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
        groups.append({"params": decay_params, "weight_decay": weight_decay})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return groups


@torch.no_grad()
def clip_and_compute_grad_norm(
    wrapped_model: torch.nn.Module,
    max_norm: float,
    is_fsdp: bool,
    device: torch.device,
) -> float:
    """Compute exact global L2 gradient norm (correctly handling FSDP sharded + replicated params) and clip."""
    sharded_ids = wrapped_model._sharded_param_ids if is_fsdp and hasattr(wrapped_model, "_sharded_param_ids") else set()

    sharded_sq = torch.zeros((), device=device, dtype=torch.float32)
    replicated_sq = torch.zeros((), device=device, dtype=torch.float32)
    grads: list[torch.Tensor] = []

    seen: set[int] = set()
    for p in wrapped_model.parameters():
        if p.grad is None or id(p) in seen:
            continue
        seen.add(id(p))
        g = p.grad
        grads.append(g)
        sq = g.detach().float().pow(2).sum()
        if id(p) in sharded_ids:
            sharded_sq += sq
        else:
            replicated_sq += sq

    if is_fsdp and dist.is_initialized():
        dist.all_reduce(sharded_sq, op=dist.ReduceOp.SUM)

    total_norm = torch.sqrt(sharded_sq + replicated_sq)
    norm_val = float(total_norm.item())

    if max_norm > 0 and norm_val > max_norm:
        clip_coef = max_norm / (norm_val + 1e-6)
        for g in grads:
            g.mul_(clip_coef)

    return norm_val


def load_memmap_dataset(data_dir: Path, split: str, dtype_name: str = "uint16") -> np.ndarray:
    path = data_dir / f"owt_{split}.bin"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing tokenized dataset {path}. Run scripts/prepare_owt.py first or pass --synthetic_data."
        )
    dtype = np.dtype(dtype_name)
    return np.memmap(path, dtype=dtype, mode="r")


def sample_train_batch(
    dataset: np.ndarray,
    batch_size: int,
    context_length: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = len(dataset) - context_length - 1
    starts = rng.integers(0, max_start, size=(batch_size,))
    x_np = np.stack([dataset[s : s + context_length] for s in starts]).astype(np.int64)
    y_np = np.stack([dataset[s + 1 : s + 1 + context_length] for s in starts]).astype(np.int64)
    x = torch.from_numpy(x_np)
    y = torch.from_numpy(y_np)
    if device.type == "cuda":
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x = x.to(device)
        y = y.to(device)
    return x, y


def build_fixed_validation_indices(
    dataset_len: int,
    num_valid_seqs: int,
    context_length: int,
) -> np.ndarray:
    """Create deterministic, evenly-spaced starting indices for `num_valid_seqs` validation sequences."""
    max_start = dataset_len - context_length - 1
    if max_start <= 0:
        raise ValueError(f"Validation dataset too short ({dataset_len}) for context_length={context_length}.")
    if num_valid_seqs * (context_length + 1) <= dataset_len:
        stride = max_start // max(1, num_valid_seqs)
        return np.arange(num_valid_seqs, dtype=np.int64) * max(1, stride)
    return np.linspace(0, max_start, num=num_valid_seqs, dtype=np.int64)


@torch.no_grad()
def evaluate_validation(
    wrapped_model: torch.nn.Module,
    raw_model: BasicsTransformerLM,
    val_dataset: np.ndarray,
    val_starts: np.ndarray,
    context_length: int,
    eval_micro_batch_size: int,
    autocast_ctx,
    device: torch.device,
    rank: int,
    world_size: int,
) -> tuple[float, tuple[int, int]]:
    """Evaluate exact average loss over `num_valid_seqs` x `context_length` (~1M tokens), distributed across ranks."""
    wrapped_model.eval()
    total_seqs = len(val_starts)
    local_starts = val_starts[rank::world_size]

    local_loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    local_token_count = torch.zeros((), device=device, dtype=torch.float64)

    use_chunked = isinstance(raw_model.lm_head, ChunkedLMHead)

    for offset in range(0, len(local_starts), eval_micro_batch_size):
        batch_starts = local_starts[offset : offset + eval_micro_batch_size]
        x_np = np.stack([val_dataset[s : s + context_length] for s in batch_starts]).astype(np.int64)
        y_np = np.stack([val_dataset[s + 1 : s + 1 + context_length] for s in batch_starts]).astype(np.int64)
        x = torch.from_numpy(x_np).to(device, non_blocking=(device.type == "cuda"))
        y = torch.from_numpy(y_np).to(device, non_blocking=(device.type == "cuda"))

        with autocast_ctx():
            if use_chunked:
                raw_model.lm_head.set_targets(y)
                loss = wrapped_model(x)
            else:
                logits = wrapped_model(x)
                loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))

        n_tok = float(y.numel())
        local_loss_sum += loss.double() * n_tok
        local_token_count += n_tok

    if dist.is_initialized():
        dist.all_reduce(local_loss_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(local_token_count, op=dist.ReduceOp.SUM)

    wrapped_model.train()
    mean_val_loss = float((local_loss_sum / torch.clamp(local_token_count, min=1.0)).item())
    return mean_val_loss, (total_seqs, context_length)


def save_checkpoint(
    output_dir: Path,
    step: int,
    wrapped_model: torch.nn.Module,
    raw_model: BasicsTransformerLM,
    is_fsdp: bool,
    rank: int,
    val_losses_history: list[float],
) -> None:
    ckpt_dir = output_dir / "checkpoints"
    if is_fsdp:
        full_state = wrapped_model.gather_full_params()
        if rank == 0:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"step": step, "model": {k: v.cpu() for k, v in full_state.items()}, "val_losses": val_losses_history},
                ckpt_dir / f"ckpt_step_{step}.pt",
            )
    elif rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "step": step,
                "model": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
                "val_losses": val_losses_history,
            },
            ckpt_dir / f"ckpt_step_{step}.pt",
        )


def train_worker(rank: int, world_size: int, args: argparse.Namespace) -> None:
    launched_by_torchrun = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    local_rank = int(os.environ.get("LOCAL_RANK", rank))

    use_cuda = torch.cuda.is_available() and not args.cpu
    backend = "nccl" if use_cuda else "gloo"

    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if args.bind_numa:
            bind_numa_affinity(local_rank)
    else:
        device = torch.device("cpu")

    if not dist.is_initialized():
        if not launched_by_torchrun:
            os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
            os.environ.setdefault("MASTER_PORT", str(args.master_port))
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)

    output_dir = Path(args.output_dir)
    logger = setup_logging(output_dir, rank)

    # Resolve dataset & vocab size
    data_dir = Path(args.data_dir)
    meta_path = data_dir / "meta.json"
    dtype_name = "uint16"
    if not args.synthetic_data and meta_path.exists():
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        if args.vocab_size is None:
            args.vocab_size = int(meta["vocab_size"])
        dtype_name = meta.get("dtype", "uint16")
    if args.vocab_size is None:
        args.vocab_size = 50257 if not args.synthetic_data else 1024

    if args.synthetic_data:
        rng_data = np.random.default_rng(seed=1234)
        min_len = max(args.context_length * (args.num_valid_seqs + 4), args.context_length * 32)
        train_data = rng_data.integers(0, args.vocab_size, size=(min_len,), dtype=np.uint16)
        val_data = rng_data.integers(0, args.vocab_size, size=(min_len,), dtype=np.uint16)
    else:
        train_data = load_memmap_dataset(data_dir, "train", dtype_name=dtype_name)
        val_data = load_memmap_dataset(data_dir, "valid", dtype_name=dtype_name)

    val_starts = build_fixed_validation_indices(len(val_data), args.num_valid_seqs, args.context_length)

    # Resolve model hyperparameters
    preset = MODEL_PRESETS[args.model_size]
    d_model = args.d_model or preset["d_model"]
    d_ff = args.d_ff or preset["d_ff"]
    num_layers = args.num_layers or preset["num_layers"]
    num_heads = args.num_heads or preset["num_heads"]

    args.d_model = d_model
    args.d_ff = d_ff
    args.num_layers = num_layers
    args.num_heads = num_heads
    args.device = str(device)
    args.batch_size = args.micro_batch_size * args.grad_accum_steps * world_size

    torch.manual_seed(args.seed + rank)
    np_rng = np.random.default_rng(seed=args.seed + 1000 * rank)

    raw_model = BasicsTransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
        d_ff=d_ff,
        rope_theta=args.rope_theta,
    ).to(device)

    total_params = raw_model.get_num_params()

    # Apply leaderboard optimizations before wrapping with DDP/FSDP
    attn_backend = args.attn_backend
    if attn_backend == "triton" and not use_cuda:
        attn_backend = "sdpa"
    optimize_transformer_lm(
        raw_model,
        attn_backend=attn_backend,
        use_chunked_ce=args.use_chunked_ce,
        ce_chunk_size=args.ce_chunk_size,
        activation_checkpointing=args.activation_checkpointing,
        compile_blocks=(args.compile and args.parallel_mode != "fsdp"),
    )

    compute_dtype = None
    if args.dtype == "bf16" and use_cuda:
        compute_dtype = torch.bfloat16
    elif args.dtype == "fp16" and use_cuda:
        compute_dtype = torch.float16

    is_fsdp = args.parallel_mode == "fsdp"
    if args.parallel_mode == "fsdp":
        wrapped_model: torch.nn.Module = FSDP(raw_model, compute_dtype=compute_dtype)
    elif args.parallel_mode in ("ddp_bucketed", "ddp_zero1"):
        wrapped_model = DDPBucketed(raw_model, bucket_size_mb=args.bucket_size_mb)
    elif args.parallel_mode == "ddp_individual":
        wrapped_model = DDPIndividualParameters(raw_model)
    else:
        raise ValueError(f"Unknown parallel_mode: {args.parallel_mode}")

    param_groups = build_optimizer_param_groups(wrapped_model, weight_decay=args.weight_decay)
    adamw_kwargs: dict[str, Any] = {
        "lr": args.learning_rate,
        "betas": (args.beta1, args.beta2),
        "eps": args.eps,
        "weight_decay": args.weight_decay,
    }
    if use_cuda:
        adamw_kwargs["fused"] = True

    if args.parallel_mode == "ddp_zero1":
        optimizer: torch.optim.Optimizer = ShardedOptimizer(param_groups, torch.optim.AdamW, **adamw_kwargs)
    else:
        optimizer = torch.optim.AdamW(param_groups, **adamw_kwargs)

    def autocast_ctx():
        if compute_dtype is not None:
            return torch.autocast(device_type="cuda", dtype=compute_dtype)
        return nullcontext()

    wandb_run = None
    metrics_fp = None
    if rank == 0:
        logger.info(
            f"Starting distributed training | world_size={world_size} | backend={backend} | "
            f"parallel_mode={args.parallel_mode} | dtype={args.dtype} | attn={attn_backend} | "
            f"chunked_ce={args.use_chunked_ce} | ac={args.activation_checkpointing} | compile={args.compile}"
        )
        logger.info(
            f"Model={args.model_size} ({total_params / 1e6:.2f}M params) | "
            f"d_model={d_model}, d_ff={d_ff}, layers={num_layers}, heads={num_heads}, "
            f"vocab={args.vocab_size}, seqlen={args.context_length}"
        )
        tokens_per_step = args.batch_size * args.context_length
        logger.info(
            f"Global batch_size={args.batch_size} (micro={args.micro_batch_size} x accum={args.grad_accum_steps} "
            f"x world={world_size}) = {tokens_per_step:,} tokens/step | "
            f"val_shape=({args.num_valid_seqs}, {args.context_length}) = {args.num_valid_seqs * args.context_length:,} tokens | "
            f"max_time_hours={args.max_time_hours} | max_iters={args.max_iters}"
        )
        wandb_run = init_wandb(args=args, model=None)
        metrics_fp = open(output_dir / "metrics.jsonl", "a", encoding="utf-8")

    train_losses: list[float] = []
    train_iters: list[int] = []
    train_times_hours: list[float] = []
    val_losses: list[float] = []
    val_iters: list[int] = []
    val_times_hours: list[float] = []
    last8_val_losses: deque[float] = deque(maxlen=8)

    use_chunked = isinstance(raw_model.lm_head, ChunkedLMHead)
    start_time = time.time()
    max_time_sec = args.max_time_hours * 3600.0 if args.max_time_hours > 0 else float("inf")
    tokens_seen = 0
    step = 0
    last_val_step = -1
    last_eval_time = start_time

    wrapped_model.train()
    while step < args.max_iters:
        step_t0 = time.perf_counter()
        elapsed = time.time() - start_time

        # Broadcast stop decision from rank 0 so all ranks exit cleanly together
        should_stop = torch.tensor([1 if elapsed >= max_time_sec else 0], device=device, dtype=torch.int32)
        if dist.is_initialized():
            dist.broadcast(should_stop, src=0)
        if should_stop.item() == 1:
            break

        lr = get_lr_schedule(step, elapsed, args)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = torch.zeros((), device=device, dtype=torch.float32)

        for micro_idx in range(args.grad_accum_steps):
            is_last_micro = micro_idx == args.grad_accum_steps - 1
            sync_ctx = nullcontext() if is_last_micro else wrapped_model.no_sync()

            x, y = sample_train_batch(train_data, args.micro_batch_size, args.context_length, np_rng, device)
            with sync_ctx:
                with autocast_ctx():
                    if use_chunked:
                        raw_model.lm_head.set_targets(y)
                        loss = wrapped_model(x)
                    else:
                        logits = wrapped_model(x)
                        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
                    scaled_loss = loss / args.grad_accum_steps
                scaled_loss.backward()
            accum_loss += loss.detach().float() / args.grad_accum_steps

        wrapped_model.finish_gradient_synchronization()
        grad_norm = clip_and_compute_grad_norm(wrapped_model, args.grad_clip, is_fsdp=is_fsdp, device=device)
        optimizer.step()

        if use_cuda:
            torch.cuda.synchronize()

        # Average reported train loss across all ranks
        if dist.is_initialized():
            dist.all_reduce(accum_loss, op=dist.ReduceOp.SUM)
            accum_loss /= world_size
        loss_val = float(accum_loss.item())

        step += 1
        step_dt = time.perf_counter() - step_t0
        step_tokens = args.batch_size * args.context_length
        tokens_seen += step_tokens
        tok_per_sec = step_tokens / max(1e-6, step_dt)
        elapsed = time.time() - start_time

        if step % args.log_interval == 0 or step == 1:
            if rank == 0:
                gpu_mem_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if use_cuda else 0.0
                wall_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                logger.info(
                    f"[TRAIN] wall_time={wall_str} | elapsed={elapsed:.1f}s ({elapsed / 3600:.3f}h) | "
                    f"step={step} | tokens={tokens_seen:,} | loss={loss_val:.4f} | grad_norm={grad_norm:.4f} | "
                    f"lr={lr:.3e} | dt={step_dt * 1000:.1f}ms | tok/s={tok_per_sec:,.0f} | peak_mem={gpu_mem_mb:.0f}MB"
                )
                train_losses.append(loss_val)
                train_iters.append(step)
                train_times_hours.append(elapsed / 3600.0)
                if metrics_fp is not None:
                    metrics_fp.write(
                        json.dumps(
                            {
                                "type": "train",
                                "wall_time": wall_str,
                                "elapsed_seconds": elapsed,
                                "step": step,
                                "tokens_seen": tokens_seen,
                                "loss": loss_val,
                                "grad_norm": grad_norm,
                                "lr": lr,
                                "step_ms": step_dt * 1000.0,
                                "tok_per_sec": tok_per_sec,
                                "peak_mem_mb": gpu_mem_mb,
                            }
                        )
                        + "\n"
                    )
                    metrics_fp.flush()
                log_training_metrics(
                    wandb_run,
                    iteration=step,
                    loss=loss_val,
                    learning_rate=lr,
                    elapsed_time=elapsed,
                    **{
                        "train/grad_norm": grad_norm,
                        "train/tok_per_sec": tok_per_sec,
                        "train/tokens_seen": tokens_seen,
                        "system/peak_gpu_mem_mb": gpu_mem_mb,
                    },
                )

        # Validation trigger: every eval_interval steps OR every eval_time_minutes
        time_for_eval = args.eval_time_minutes > 0 and (time.time() - last_eval_time) >= args.eval_time_minutes * 60.0
        do_eval = torch.tensor(
            [1 if (step % args.eval_interval == 0 or time_for_eval) else 0],
            device=device,
            dtype=torch.int32,
        )
        if dist.is_initialized():
            dist.broadcast(do_eval, src=0)

        if do_eval.item() == 1:
            last_eval_time = time.time()
            last_val_step = step
            val_loss, val_shape = evaluate_validation(
                wrapped_model=wrapped_model,
                raw_model=raw_model,
                val_dataset=val_data,
                val_starts=val_starts,
                context_length=args.context_length,
                eval_micro_batch_size=args.eval_micro_batch_size,
                autocast_ctx=autocast_ctx,
                device=device,
                rank=rank,
                world_size=world_size,
            )
            elapsed = time.time() - start_time
            if rank == 0:
                wall_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                val_losses.append(val_loss)
                val_iters.append(step)
                val_times_hours.append(elapsed / 3600.0)
                last8_val_losses.append(val_loss)
                avg_last8 = sum(last8_val_losses) / len(last8_val_losses)

                logger.info(
                    f"[VALID] wall_time={wall_str} | elapsed={elapsed:.1f}s ({elapsed / 3600:.3f}h) | "
                    f"step={step} | val_data_shape={val_shape} ({val_shape[0] * val_shape[1]:,} tokens) | "
                    f"val_loss={val_loss:.4f} | last_{len(last8_val_losses)}_avg_val_loss={avg_last8:.4f}"
                )
                if metrics_fp is not None:
                    metrics_fp.write(
                        json.dumps(
                            {
                                "type": "valid",
                                "wall_time": wall_str,
                                "elapsed_seconds": elapsed,
                                "step": step,
                                "val_data_shape": list(val_shape),
                                "val_tokens": val_shape[0] * val_shape[1],
                                "val_loss": val_loss,
                                "last8_avg_val_loss": avg_last8,
                            }
                        )
                        + "\n"
                    )
                    metrics_fp.flush()
                log_validation_metrics(
                    wandb_run,
                    iteration=step,
                    val_loss=val_loss,
                    elapsed_time=elapsed,
                    train_losses=train_losses,
                    val_losses=val_losses,
                    train_iterations=train_iters,
                    val_iterations=val_iters,
                    train_times_hours=train_times_hours,
                    val_times_hours=val_times_hours,
                    **{
                        "val/last8_avg_loss": avg_last8,
                        "val/num_seqs": val_shape[0],
                        "val/seq_len": val_shape[1],
                    },
                )

        if args.save_interval > 0 and step % args.save_interval == 0:
            save_checkpoint(output_dir, step, wrapped_model, raw_model, is_fsdp, rank, val_losses)

    # Final validation at end of training if we didn't just validate on this exact step (synchronized across ALL ranks)
    if last_val_step != step:
        val_loss, val_shape = evaluate_validation(
            wrapped_model=wrapped_model,
            raw_model=raw_model,
            val_dataset=val_data,
            val_starts=val_starts,
            context_length=args.context_length,
            eval_micro_batch_size=args.eval_micro_batch_size,
            autocast_ctx=autocast_ctx,
            device=device,
            rank=rank,
            world_size=world_size,
        )
        elapsed = time.time() - start_time
        if rank == 0:
            wall_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            val_losses.append(val_loss)
            val_iters.append(step)
            val_times_hours.append(elapsed / 3600.0)
            last8_val_losses.append(val_loss)
            avg_last8 = sum(last8_val_losses) / len(last8_val_losses)
            logger.info(
                f"[VALID-FINAL] wall_time={wall_str} | elapsed={elapsed:.1f}s ({elapsed / 3600:.3f}h) | "
                f"step={step} | val_data_shape={val_shape} | val_loss={val_loss:.4f} | "
                f"final_last_{len(last8_val_losses)}_avg_val_loss={avg_last8:.4f}"
            )
            log_validation_metrics(
                wandb_run,
                iteration=step,
                val_loss=val_loss,
                elapsed_time=elapsed,
                train_losses=train_losses,
                val_losses=val_losses,
                train_iterations=train_iters,
                val_iterations=val_iters,
                train_times_hours=train_times_hours,
                val_times_hours=val_times_hours,
                **{"val/last8_avg_loss": avg_last8},
            )

    if args.save_final_checkpoint:
        save_checkpoint(output_dir, step, wrapped_model, raw_model, is_fsdp, rank, val_losses)

    if rank == 0:
        if metrics_fp is not None:
            metrics_fp.close()
        finish_wandb(wandb_run)

    dist.barrier()
    dist.destroy_process_group()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Distributed OpenWebText LLM Pretraining (Assignment 3)")
    # Data & Output
    parser.add_argument("--data_dir", type=str, default="data/owt")
    parser.add_argument("--synthetic_data", action="store_true", help="Use synthetic random token IDs for smoke testing.")
    parser.add_argument("--output_dir", type=str, default="runs/owt_distributed")

    # Model
    parser.add_argument("--model_size", type=str, default="xl_gpt2", choices=list(MODEL_PRESETS.keys()))
    parser.add_argument("--vocab_size", type=int, default=None)
    parser.add_argument("--context_length", type=int, default=4096)
    parser.add_argument("--d_model", type=int, default=None)
    parser.add_argument("--d_ff", type=int, default=None)
    parser.add_argument("--num_layers", type=int, default=None)
    parser.add_argument("--num_heads", type=int, default=None)
    parser.add_argument("--rope_theta", type=float, default=10000.0)

    # Parallelism & Systems
    parser.add_argument(
        "--parallel_mode",
        type=str,
        default="fsdp",
        choices=["fsdp", "ddp_zero1", "ddp_bucketed", "ddp_individual"],
    )
    parser.add_argument("--bucket_size_mb", type=float, default=25.0)
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--attn_backend", type=str, default="sdpa", choices=["sdpa", "triton", "pytorch_fa2", "naive"])
    parser.add_argument("--use_chunked_ce", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ce_chunk_size", type=int, default=1024)
    parser.add_argument("--activation_checkpointing", type=str, default="block", choices=["none", "half", "block"])
    parser.add_argument("--compile", action="store_true", help="Compile Transformer blocks (recommended for DDP/ZeRO-1).")
    parser.add_argument("--bind_numa", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution with gloo backend.")
    parser.add_argument("--nproc", type=int, default=2, help="Number of processes when launched without torchrun.")
    parser.add_argument("--master_port", type=int, default=29501)

    # Training & Optimizer
    parser.add_argument("--micro_batch_size", type=int, default=2)
    parser.add_argument("--grad_accum_steps", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--min_learning_rate", type=float, default=3e-5)
    parser.add_argument("--lr_schedule", type=str, default="wsd_time", choices=["wsd_time", "cosine_time", "cosine_step"])
    parser.add_argument("--decay_fraction", type=float, default=0.15, help="Final time fraction for WSD cooldown.")
    parser.add_argument("--warmup_iters", type=int, default=200)
    parser.add_argument("--max_iters", type=int, default=100000)
    parser.add_argument("--max_time_hours", type=float, default=8.0)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)

    # Validation & Logging
    parser.add_argument("--num_valid_seqs", type=int, default=256, help="256 x 4096 = 1M tokens per assignment3.md")
    parser.add_argument("--eval_micro_batch_size", type=int, default=4)
    parser.add_argument("--eval_time_minutes", type=float, default=0.0, help="Optional periodic wall-clock eval interval.")
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--save_interval", type=int, default=0)
    parser.add_argument("--save_final_checkpoint", action="store_true")

    add_wandb_args(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        train_worker(rank, world_size, args)
    else:
        mp.spawn(train_worker, args=(args.nproc, args), nprocs=args.nproc, join=True)


if __name__ == "__main__":
    main()
