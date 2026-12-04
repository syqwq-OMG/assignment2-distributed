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
- Detailed structured file logging (`train.log` + `metrics.jsonl` + SwanLab JSONL) and SwanLab integration (`swanlab_config.py`)
- NUMA-aware CPU affinity binding matching `doc/topo-table.md`

Launch examples:
    # Recommended 2-GPU run (NV12 same NUMA node):
    CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 scripts/train_distributed.py \
        --data_dir data/owt --model_size xl_gpt2 --parallel_mode fsdp --dtype bf16 \
        --max_time_hours 8.0 --use_swanlab --swanlab_run_name xl-fsdp-2gpu

    # Local CPU smoke test (synthetic data, 2 processes via gloo):
    python scripts/train_distributed.py --nproc 2 --synthetic_data --model_size tiny \
        --context_length 64 --valid_seqs 8 --micro_batch_size 2 --max_iters 10 --eval_interval 5 --no-use_swanlab
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import math
import os
import sys
import time
from collections import deque
from contextlib import nullcontext
from pathlib import Path
from typing import Any

# Ensure repo root and cs336-basics are importable when run directly under shared `/env/a3`
_REPO_ROOT = Path(__file__).resolve().parent.parent
for _path in (_REPO_ROOT / "cs336-basics", _REPO_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from cs336_basics.model import BasicsTransformerLM
from cs336_basics.optimizer import get_cosine_lr
from cs336_systems.ddp import DDPBucketed, DDPIndividualParameters
from cs336_systems.fsdp import FSDP
from cs336_systems.fused_ops import ChunkedLMHead, apply_logit_softcap, optimize_transformer_lm
from cs336_systems.optimizers import AsyncBatchPrefetcher, EmaWeights, build_distributed_optimizers
from cs336_systems.swanlab_config import (
    TRAINING_BUDGET_SECONDS,
    add_swanlab_args,
    finish_swanlab,
    get_elapsed_time,
    get_local_log_file,
    init_swanlab,
    log_training_metrics,
    log_validation_metrics,
    start_training_timer,
    training_budget_exceeded,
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
    level = logging.INFO if rank == 0 else logging.WARNING
    logger = logging.getLogger("train_distributed")
    logger.setLevel(level)
    logger.propagate = False
    logger.handlers.clear()

    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    root_logger.handlers.clear()

    fmt = logging.Formatter("[%(asctime)s][Rank %(rank)s][%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    class _RankFilter(logging.Filter):
        def filter(self, record):
            record.rank = rank
            return True

    rank_filter = _RankFilter()

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    sh.addFilter(rank_filter)
    logger.addHandler(sh)
    root_logger.addHandler(sh)

    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(output_dir / "train.log", mode="a", encoding="utf-8")
        fh.setFormatter(fmt)
        fh.addFilter(rank_filter)
        logger.addHandler(fh)
        root_logger.addHandler(fh)

    return logger


def get_lr_multiplier(
    step: int,
    sched_elapsed_seconds: float,
    args: argparse.Namespace,
    sched_budget_seconds: float | None = None,
) -> float:
    """Compute LR multiplier in [lr_min_ratio, 1.0] for WSD (linear/cosine) or Cosine schedules."""
    min_ratio = args.lr_min_ratio
    if min_ratio is None:
        min_ratio = args.min_learning_rate / max(1e-12, args.learning_rate)

    if step < args.warmup_iters:
        return (step + 1) / max(1, args.warmup_iters)

    total_sec = (
        sched_budget_seconds
        if (sched_budget_seconds is not None and math.isfinite(sched_budget_seconds))
        else (args.max_time_hours * 3600.0)
    )
    if args.lr_schedule == "wsd_time" and total_sec > 0 and args.max_time_hours > 0:
        decay_start = total_sec * (1.0 - args.decay_fraction)
        if sched_elapsed_seconds < decay_start:
            return 1.0
        progress = min(1.0, (sched_elapsed_seconds - decay_start) / max(1e-6, total_sec - decay_start))
        if args.wsd_decay_shape == "linear":
            return 1.0 + progress * (min_ratio - 1.0)
        coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + coeff * (1.0 - min_ratio)

    if args.lr_schedule == "cosine_time" and total_sec > 0 and args.max_time_hours > 0:
        progress = min(1.0, sched_elapsed_seconds / max(1e-6, total_sec))
        coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + coeff * (1.0 - min_ratio)

    return get_cosine_lr(
        it=step,
        max_learning_rate=1.0,
        min_learning_rate=min_ratio,
        warmup_iters=args.warmup_iters,
        cosine_cycle_iters=args.max_iters,
    )


@torch.no_grad()
def clip_and_compute_grad_norm(
    wrapped_model: torch.nn.Module,
    max_norm: float,
    is_fsdp: bool,
    device: torch.device,
) -> float:
    """Compute exact global L2 gradient norm using fused foreach norms and clip if `max_norm > 0`."""
    sharded_ids = wrapped_model._sharded_param_ids if is_fsdp and hasattr(wrapped_model, "_sharded_param_ids") else set()

    sharded_grads: list[torch.Tensor] = []
    replicated_grads: list[torch.Tensor] = []
    all_grads: list[torch.Tensor] = []

    seen: set[int] = set()
    for p in wrapped_model.parameters():
        if p.grad is None or id(p) in seen:
            continue
        seen.add(id(p))
        g = p.grad
        all_grads.append(g)
        if id(p) in sharded_ids:
            sharded_grads.append(g)
        else:
            replicated_grads.append(g)

    def _sum_sq(grad_list: list[torch.Tensor]) -> torch.Tensor:
        if not grad_list:
            return torch.zeros((), device=device, dtype=torch.float32)
        norms = torch._foreach_norm(grad_list, 2.0)
        return torch.stack([n.float().pow(2) for n in norms]).sum()

    sharded_sq = _sum_sq(sharded_grads)
    replicated_sq = _sum_sq(replicated_grads)

    if is_fsdp and dist.is_initialized():
        dist.all_reduce(sharded_sq, op=dist.ReduceOp.SUM)

    total_norm = torch.sqrt(sharded_sq + replicated_sq)
    norm_val = float(total_norm.item())

    if max_norm > 0.0 and norm_val > max_norm and all_grads:
        clip_coef = max_norm / (norm_val + 1e-6)
        torch._foreach_mul_(all_grads, clip_coef)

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
    logit_softcap: float = 0.0,
) -> tuple[float, tuple[int, int], int, int]:
    """Evaluate exact average loss over `valid_seqs` x `context_length` (~1M tokens), distributed across ranks."""
    wrapped_model.eval()
    total_seqs = len(val_starts)
    local_starts = val_starts[rank::world_size]

    local_loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    local_token_count = torch.zeros((), device=device, dtype=torch.float64)
    local_seq_count = torch.zeros((), device=device, dtype=torch.int64)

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
                logits = apply_logit_softcap(wrapped_model(x).float(), logit_softcap)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

        n_tok = float(y.numel())
        local_loss_sum += loss.double() * n_tok
        local_token_count += n_tok
        local_seq_count += int(y.size(0))

    if dist.is_initialized():
        dist.all_reduce(local_loss_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(local_token_count, op=dist.ReduceOp.SUM)
        dist.all_reduce(local_seq_count, op=dist.ReduceOp.SUM)

    wrapped_model.train()
    mean_val_loss = float((local_loss_sum / torch.clamp(local_token_count, min=1.0)).item())
    valid_seqs_done = int(local_seq_count.item())
    valid_tokens_done = int(round(local_token_count.item()))
    return mean_val_loss, (total_seqs, context_length), valid_seqs_done, valid_tokens_done


def save_checkpoint(
    output_dir: Path,
    step: int,
    wrapped_model: torch.nn.Module,
    raw_model: BasicsTransformerLM,
    is_fsdp: bool,
    rank: int,
    val_losses_history: list[float],
    elapsed_seconds: float = 0.0,
) -> None:
    ckpt_dir = output_dir / "checkpoints"
    if is_fsdp:
        full_state = wrapped_model.gather_full_params()
        if rank == 0:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "step": step,
                    "elapsed_seconds": elapsed_seconds,
                    "model": {k: v.cpu() for k, v in full_state.items()},
                    "val_losses": val_losses_history,
                },
                ckpt_dir / f"ckpt_step_{step}.pt",
            )
    elif rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "step": step,
                "elapsed_seconds": elapsed_seconds,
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
    args.num_valid_seqs = args.valid_seqs
    data_dir = Path(args.data_dir)
    meta_path = data_dir / "meta.json"
    dtype_name = "uint16"
    tokenizer_name = "synthetic" if args.synthetic_data else "gpt2"
    if not args.synthetic_data and meta_path.exists():
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        if args.vocab_size is None:
            args.vocab_size = int(meta["vocab_size"])
        dtype_name = meta.get("dtype", "uint16")
        tokenizer_name = meta.get("tokenizer", "gpt2")
    if args.vocab_size is None:
        args.vocab_size = 50257 if not args.synthetic_data else 1024

    if args.synthetic_data:
        rng_data = np.random.default_rng(seed=1234)
        min_len = max(args.context_length * (args.valid_seqs + 4), args.context_length * 32)
        train_data = rng_data.integers(0, args.vocab_size, size=(min_len,), dtype=np.uint16)
        val_data = rng_data.integers(0, args.vocab_size, size=(min_len,), dtype=np.uint16)
    else:
        train_data = load_memmap_dataset(data_dir, "train", dtype_name=dtype_name)
        val_data = load_memmap_dataset(data_dir, "valid", dtype_name=dtype_name)

    val_starts = build_fixed_validation_indices(len(val_data), args.valid_seqs, args.context_length)

    # Resolve model hyperparameters & populate SwanLab config attributes
    preset = MODEL_PRESETS[args.model_size]
    d_model = args.d_model or preset["d_model"]
    d_ff = args.d_ff or preset["d_ff"]
    num_layers = args.num_layers or preset["num_layers"]
    num_heads = args.num_heads or preset["num_heads"]

    args.d_model = d_model
    args.d_ff = d_ff
    args.num_layers = num_layers
    args.num_heads = num_heads
    args.seqlen = args.context_length
    args.device = str(device)
    args.world_size = world_size
    args.gradient_accumulation_steps = args.grad_accum_steps
    args.batch_size = args.micro_batch_size * args.grad_accum_steps * world_size
    args.num_eval_batches = math.ceil(math.ceil(args.valid_seqs / world_size) / args.eval_micro_batch_size)
    args.tokenizer = tokenizer_name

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

    tie_embeddings = args.tie_embeddings
    if tie_embeddings and args.parallel_mode == "fsdp":
        if rank == 0:
            logger.warning("Disabling --tie_embeddings under FSDP (FSDP requires distinct sharded embedding/lm_head params).")
        tie_embeddings = False

    # Apply leaderboard optimizations before wrapping with DDP/FSDP
    attn_backend = args.attn_backend
    if attn_backend == "triton" and not use_cuda:
        attn_backend = "sdpa"
    optimize_transformer_lm(
        raw_model,
        attn_backend=attn_backend,
        use_chunked_ce=args.use_chunked_ce,
        ce_chunk_size=args.ce_chunk_size,
        logit_softcap=args.logit_softcap,
        qk_norm=args.qk_norm,
        attn_gate=args.attn_gate,
        attn_scale=args.attn_scale,
        tie_embeddings=tie_embeddings,
        zero_init_residual=args.zero_init_residual,
        activation_checkpointing=args.activation_checkpointing,
        compile_blocks=(args.compile and args.parallel_mode != "fsdp"),
    )

    total_params = sum(p.numel() for p in raw_model.parameters())
    raw_model._unsharded_num_parameters = total_params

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

    optimizers = build_distributed_optimizers(
        wrapped_model,
        optimizer_type=args.optimizer,
        parallel_mode=args.parallel_mode,
        learning_rate=args.learning_rate,
        muon_lr=args.muon_lr,
        embed_lr=args.embed_lr,
        weight_decay=args.weight_decay,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        cautious_wd=args.cautious_wd,
        use_cuda=use_cuda,
    )

    ema = EmaWeights(wrapped_model, decay=args.ema_decay) if args.ema else None
    ema_start = args.warmup_iters if args.ema_start < 0 else args.ema_start

    prefetcher = (
        AsyncBatchPrefetcher(
            train_data,
            args.micro_batch_size,
            args.context_length,
            device,
            rank=rank,
            world_size=world_size,
            seed=args.seed,
            sampling=args.data_sampling,
        )
        if args.prefetch
        else None
    )

    def autocast_ctx():
        if compute_dtype is not None:
            return torch.autocast(device_type="cuda", dtype=compute_dtype)
        return nullcontext()

    swanlab_run = None
    metrics_fp = None
    if rank == 0:
        logger.info(
            f"Starting distributed training | world_size={world_size} | backend={backend} | "
            f"parallel_mode={args.parallel_mode} | optimizer={args.optimizer} | dtype={args.dtype} | "
            f"attn={attn_backend} | qk_norm={args.qk_norm} | softcap={args.logit_softcap} | "
            f"tie_emb={tie_embeddings} | ema={args.ema} | sampling={args.data_sampling} | "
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
            f"val_shape=({args.valid_seqs}, {args.context_length}) = {args.valid_seqs * args.context_length:,} tokens | "
            f"max_time_hours={args.max_time_hours} | max_iters={args.max_iters}"
        )
        # Initialize SwanLab & local JSONL log BEFORE starting the formal 8-hour training timer
        swanlab_run = init_swanlab(args=args, model=raw_model)
        logger.info(f"SwanLab local JSONL log: {get_local_log_file()}")
        metrics_fp = open(output_dir / "metrics.jsonl", "a", encoding="utf-8")

    if dist.is_initialized():
        dist.barrier()

    start_training_timer(elapsed_offset=args.elapsed_offset)

    val_losses: list[float] = []
    last8_val_losses: deque[float] = deque(maxlen=8)

    use_chunked = isinstance(raw_model.lm_head, ChunkedLMHead)
    raw_budget_sec = (
        min(args.max_time_hours * 3600.0, float(TRAINING_BUDGET_SECONDS)) if args.max_time_hours > 0 else float("inf")
    )
    eval_buffer_sec = args.final_eval_buffer_sec if (math.isfinite(raw_budget_sec) and raw_budget_sec >= 300.0) else 0.0
    step_stop_sec = max(0.0, raw_budget_sec - eval_buffer_sec)

    tokens_seen = 0
    step = 0
    last_val_step = -1
    last_eval_elapsed = get_elapsed_time()
    sched_anchor_elapsed: float | None = None

    def _run_eval() -> tuple[float, tuple[int, int], int, int]:
        ema_ctx = ema.averaged() if (ema is not None and step >= ema_start) else nullcontext()
        with ema_ctx:
            return evaluate_validation(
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
                logit_softcap=args.logit_softcap,
            )

    wrapped_model.train()
    while step < args.max_iters:
        step_t0 = time.perf_counter()
        elapsed = get_elapsed_time()

        # Broadcast stop decision from rank 0 so all ranks exit cleanly together before 8h budget expires
        stop_flag = 1 if (elapsed >= step_stop_sec or training_budget_exceeded()) else 0
        should_stop = torch.tensor([stop_flag], device=device, dtype=torch.int32)
        if dist.is_initialized():
            dist.broadcast(should_stop, src=0)
        if should_stop.item() == 1:
            break

        # Anchor WSD wall-clock schedule after step 1 so torch.compile warmup does not eat LR warmup
        if step <= 1 or sched_anchor_elapsed is None:
            sched_anchor_elapsed = elapsed
        sched_budget = max(1.0, step_stop_sec - sched_anchor_elapsed) if math.isfinite(step_stop_sec) else float("inf")
        sched_elapsed = max(0.0, elapsed - sched_anchor_elapsed)

        lr_mult = get_lr_multiplier(step, sched_elapsed, args, sched_budget_seconds=sched_budget)
        for opt in optimizers:
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * lr_mult
            if getattr(opt, "_is_muon", False) and args.muon_momentum_warmup > 0:
                mom = 0.85 + 0.10 * min(1.0, step / max(1, args.muon_momentum_warmup))
                for pg in opt.param_groups:
                    pg["momentum"] = mom
        lr = optimizers[0].param_groups[0]["lr"]

        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        accum_loss = torch.zeros((), device=device, dtype=torch.float32)

        for micro_idx in range(args.grad_accum_steps):
            is_last_micro = micro_idx == args.grad_accum_steps - 1
            sync_ctx = nullcontext() if is_last_micro else wrapped_model.no_sync()

            if prefetcher is not None:
                x, y = prefetcher.next_batch()
            else:
                x, y = sample_train_batch(train_data, args.micro_batch_size, args.context_length, np_rng, device)

            with sync_ctx:
                with autocast_ctx():
                    if use_chunked:
                        raw_model.lm_head.set_targets(y)
                        loss = wrapped_model(x)
                    else:
                        logits = apply_logit_softcap(wrapped_model(x).float(), args.logit_softcap)
                        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
                    scaled_loss = loss / args.grad_accum_steps
                scaled_loss.backward()
            accum_loss += loss.detach().float() / args.grad_accum_steps

        wrapped_model.finish_gradient_synchronization()

        next_step = step + 1
        is_log_step = (next_step % args.log_interval == 0) or (next_step == 1)

        if args.grad_clip > 0.0 or is_log_step:
            grad_norm = clip_and_compute_grad_norm(wrapped_model, args.grad_clip, is_fsdp=is_fsdp, device=device)
        else:
            grad_norm = 0.0

        for opt in optimizers:
            opt.step()

        if ema is not None:
            if next_step == ema_start:
                ema.reset_from_model()
            elif next_step > ema_start:
                ema.update()

        step = next_step
        step_tokens = args.batch_size * args.context_length
        tokens_seen += step_tokens

        if is_log_step:
            if use_cuda:
                torch.cuda.synchronize()
            if dist.is_initialized():
                dist.all_reduce(accum_loss, op=dist.ReduceOp.SUM)
                accum_loss /= world_size
            loss_val = float(accum_loss.item())
            step_dt = time.perf_counter() - step_t0
            tok_per_sec = step_tokens / max(1e-6, step_dt)
            elapsed = get_elapsed_time()

            if rank == 0:
                gpu_mem_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if use_cuda else 0.0
                wall_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                logger.info(
                    f"[TRAIN] wall_time={wall_str} | elapsed={elapsed:.1f}s ({elapsed / 3600:.3f}h) | "
                    f"step={step} | tokens={tokens_seen:,} | loss={loss_val:.4f} | grad_norm={grad_norm:.4f} | "
                    f"lr={lr:.3e} | dt={step_dt * 1000:.1f}ms | tok/s={tok_per_sec:,.0f} | peak_mem={gpu_mem_mb:.0f}MB"
                )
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
                    swanlab_run,
                    iteration=step,
                    loss=loss_val,
                    learning_rate=lr,
                    grad_norm=grad_norm,
                    **{
                        "train/tok_per_sec": tok_per_sec,
                        "train/tokens_seen": tokens_seen,
                        "system/peak_gpu_mem_mb": gpu_mem_mb,
                    },
                )

        # Validation trigger: every eval_interval steps OR every eval_time_minutes
        elapsed = get_elapsed_time()
        time_for_eval = args.eval_time_minutes > 0 and (elapsed - last_eval_elapsed) >= args.eval_time_minutes * 60.0
        do_eval = torch.tensor(
            [1 if (step % args.eval_interval == 0 or time_for_eval) else 0],
            device=device,
            dtype=torch.int32,
        )
        if dist.is_initialized():
            dist.broadcast(do_eval, src=0)

        if do_eval.item() == 1:
            last_eval_elapsed = get_elapsed_time()
            last_val_step = step
            val_loss, val_shape, valid_seqs_done, valid_tokens_done = _run_eval()
            elapsed = get_elapsed_time()
            if rank == 0:
                wall_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                val_losses.append(val_loss)
                last8_val_losses.append(val_loss)
                avg_last8 = sum(last8_val_losses) / len(last8_val_losses)

                logger.info(
                    f"[VALID] wall_time={wall_str} | elapsed={elapsed:.1f}s ({elapsed / 3600:.3f}h) | "
                    f"step={step} | val_data_shape={val_shape} ({valid_tokens_done:,} tokens) | "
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
                                "val_tokens": valid_tokens_done,
                                "val_loss": val_loss,
                                "last8_avg_val_loss": avg_last8,
                            }
                        )
                        + "\n"
                    )
                    metrics_fp.flush()
                log_validation_metrics(
                    swanlab_run,
                    iteration=step,
                    val_loss=val_loss,
                    val_shape=val_shape,
                    valid_seqs=valid_seqs_done,
                    valid_tokens=valid_tokens_done,
                    **{
                        "val/last8_avg_loss": avg_last8,
                    },
                )

        if args.save_interval > 0 and step % args.save_interval == 0:
            save_checkpoint(output_dir, step, wrapped_model, raw_model, is_fsdp, rank, val_losses, get_elapsed_time())

    # Final validation at end of training if we didn't just validate on this exact step (synchronized across ALL ranks)
    if last_val_step != step:
        val_loss, val_shape, valid_seqs_done, valid_tokens_done = _run_eval()
        elapsed = get_elapsed_time()
        if rank == 0:
            wall_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            val_losses.append(val_loss)
            last8_val_losses.append(val_loss)
            avg_last8 = sum(last8_val_losses) / len(last8_val_losses)
            logger.info(
                f"[VALID-FINAL] wall_time={wall_str} | elapsed={elapsed:.1f}s ({elapsed / 3600:.3f}h) | "
                f"step={step} | val_data_shape={val_shape} | val_loss={val_loss:.4f} | "
                f"final_last_{len(last8_val_losses)}_avg_val_loss={avg_last8:.4f}"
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
                            "val_tokens": valid_tokens_done,
                            "val_loss": val_loss,
                            "last8_avg_val_loss": avg_last8,
                        }
                    )
                    + "\n"
                )
                metrics_fp.flush()
            log_validation_metrics(
                swanlab_run,
                iteration=step,
                val_loss=val_loss,
                val_shape=val_shape,
                valid_seqs=valid_seqs_done,
                valid_tokens=valid_tokens_done,
                **{"val/last8_avg_loss": avg_last8},
            )

    if args.save_final_checkpoint:
        save_checkpoint(output_dir, step, wrapped_model, raw_model, is_fsdp, rank, val_losses, get_elapsed_time())

    if prefetcher is not None:
        prefetcher.close()

    if rank == 0:
        if metrics_fp is not None:
            metrics_fp.close()
        finish_swanlab(swanlab_run)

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
    parser.add_argument("--ce_chunk_size", type=int, default=4096)
    parser.add_argument("--logit_softcap", type=float, default=0.0, help="Gemma-2 logit softcap cap*tanh(z/cap); 0 disables.")
    parser.add_argument("--qk_norm", action=argparse.BooleanOptionalAction, default=False, help="Apply RMSNorm to Q and K.")
    parser.add_argument("--attn_gate", action=argparse.BooleanOptionalAction, default=False, help="Per-head attention output gate.")
    parser.add_argument("--attn_scale", action=argparse.BooleanOptionalAction, default=False, help="Learnable scalar attention scale.")
    parser.add_argument("--tie_embeddings", action=argparse.BooleanOptionalAction, default=False, help="Tie token_embeddings and lm_head.")
    parser.add_argument("--zero_init_residual", action="store_true", help="Zero-init residual projections (when untied).")
    parser.add_argument("--activation_checkpointing", type=str, default="block", choices=["none", "half", "block"])
    parser.add_argument("--compile", action="store_true", help="Compile Transformer blocks (recommended for DDP/ZeRO-1).")
    parser.add_argument("--bind_numa", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution with gloo backend.")
    parser.add_argument("--nproc", type=int, default=2, help="Number of processes when launched without torchrun.")
    parser.add_argument("--master_port", type=int, default=29501)

    # Data Loading
    parser.add_argument("--prefetch", action=argparse.BooleanOptionalAction, default=True, help="Async double-buffered pinned H2D prefetcher.")
    parser.add_argument("--data_sampling", type=str, default="shuffled", choices=["shuffled", "random"], help="shuffled = non-overlapping permuted windows.")

    # Training & Optimizer
    parser.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "normuon"], help="normuon = NorMuon on 2D weights + fused AdamW elsewhere.")
    parser.add_argument("--micro_batch_size", type=int, default=2)
    parser.add_argument("--grad_accum_steps", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=6e-4, help="AdamW LR (or 1D/norm LR when using normuon).")
    parser.add_argument("--muon_lr", type=float, default=2e-3, help="NorMuon LR for 2D hidden weights (scaled for xl/2.7B).")
    parser.add_argument("--embed_lr", type=float, default=None, help="AdamW LR for embeddings/lm_head under normuon.")
    parser.add_argument("--min_learning_rate", type=float, default=3e-5)
    parser.add_argument("--lr_min_ratio", type=float, default=None, help="Optional final LR ratio (overrides min_learning_rate/learning_rate).")
    parser.add_argument("--lr_schedule", type=str, default="wsd_time", choices=["wsd_time", "cosine_time", "cosine_step"])
    parser.add_argument("--wsd_decay_shape", type=str, default="linear", choices=["linear", "cosine"], help="WSD cooldown shape.")
    parser.add_argument("--decay_fraction", type=float, default=0.2, help="Final time fraction for WSD cooldown.")
    parser.add_argument("--warmup_iters", type=int, default=150)
    parser.add_argument("--max_iters", type=int, default=100000)
    parser.add_argument("--max_time_hours", type=float, default=8.0)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--cautious_wd", action=argparse.BooleanOptionalAction, default=True, help="Cautious weight decay in NorMuon.")
    parser.add_argument("--muon_momentum_warmup", type=int, default=200, help="Steps to ramp NorMuon momentum 0.85 -> 0.95.")
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Global gradient clip norm (0 disables).")
    parser.add_argument("--ema", action=argparse.BooleanOptionalAction, default=False, help="Polyak EMA weight averaging for validation.")
    parser.add_argument("--ema_decay", type=float, default=0.99)
    parser.add_argument("--ema_start", type=int, default=-1, help="Step to initialize EMA (-1 = warmup_iters).")
    parser.add_argument("--seed", type=int, default=42)

    # Validation & Logging
    parser.add_argument("--eval_micro_batch_size", type=int, default=4)
    parser.add_argument("--eval_time_minutes", type=float, default=0.0, help="Optional periodic wall-clock eval interval.")
    parser.add_argument(
        "--elapsed_offset",
        type=float,
        default=0.0,
        help="Cumulative prior training seconds when resuming so total budget never exceeds 8h.",
    )
    parser.add_argument(
        "--final_eval_buffer_sec",
        type=float,
        default=60.0,
        help="Buffer before budget deadline so final validation completes with within_budget=1.",
    )
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--save_interval", type=int, default=0)
    parser.add_argument("--save_final_checkpoint", action="store_true")

    add_swanlab_args(parser)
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
