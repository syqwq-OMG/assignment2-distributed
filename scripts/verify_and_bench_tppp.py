#!/usr/bin/env python3
"""Server-side verification & benchmarking harness for TP & PP (Assignment 3 Part 2).

Usage on GPU server:
    # 1) Verify accuracy against /ai/data/3-parallel-data/*.npz (checks 1e-3 threshold!)
    CUDA_VISIBLE_DEVICES=0,1 uv run python scripts/verify_and_bench_tppp.py --mode accuracy \
        --data_dir /ai/data/3-parallel-data --world_size 2

    # 2) Benchmark speed on official benchmarking configs
    CUDA_VISIBLE_DEVICES=0,1 uv run python scripts/verify_and_bench_tppp.py --mode benchmark \
        --world_size 2 --warmup 2 --iters 5
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from cs336_systems.tppp import (
    ALLOW_TF32,
    COMPUTE_DTYPE,
    YOUR_NAME,
    pipeline_parallelism_main,
    tensor_parallelism_main,
)


def _check_npz_accuracy(ref_path: Path, got_path: Path, label: str) -> None:
    ref = np.load(ref_path)
    got = np.load(got_path)
    print(f"\n=== Accuracy Report: {label} (dtype={COMPUTE_DTYPE}, allow_tf32={ALLOW_TF32}) ===")
    max_abs_list = []
    max_rel_list = []
    pass_1e3 = 0
    total = 0

    for key in got.files:
        if key not in ref:
            continue
        r = ref[key].astype(np.float32)
        g = got[key].astype(np.float32)
        abs_err = np.abs(r - g)
        max_abs = float(abs_err.max())
        mean_abs = float(abs_err.mean())
        rel_err = float(abs_err.max() / (np.abs(r).max() + 1e-8))
        ok_1e3 = bool(np.allclose(g, r, rtol=1e-3, atol=1e-3))
        pass_1e3 += int(ok_1e3)
        total += 1
        max_abs_list.append(max_abs)
        max_rel_list.append(rel_err)
        print(
            f"  {key:30s} | max_abs={max_abs:.3e} | mean_abs={mean_abs:.3e} | "
            f"rel_max={rel_err:.3e} | allclose(1e-3)={ok_1e3}"
        )

    print(
        f"Summary ({label}): {pass_1e3}/{total} tensors pass allclose(1e-3) | "
        f"avg_max_rel={np.mean(max_rel_list):.3e} | avg_max_abs={np.mean(max_abs_list):.3e}"
    )


def _acc_worker(rank: int, world_size: int, task: str, npz_path: str, out_path: str, port: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    if torch.cuda.is_available():
        torch.cuda.set_device(rank % torch.cuda.device_count())
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    try:
        npz = np.load(npz_path)
        input_dict = {k: torch.from_numpy(npz[k]) for k in npz.files}
        if task == "tp":
            tensor_parallelism_main(rank, world_size, input=input_dict, config=None, output_path=out_path)
        else:
            pipeline_parallelism_main(
                rank, world_size, input=input_dict, config=None, num_micro_batches=4, output_path=out_path
            )
    finally:
        dist.barrier()
        dist.destroy_process_group()


def _bench_worker(rank: int, world_size: int, task: str, warmup: int, iters: int, port: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    if torch.cuda.is_available():
        torch.cuda.set_device(rank % torch.cuda.device_count())
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    try:
        tp_cfg = {"B": 8, "T": 2048, "d_model": 8192, "d_ff": 8192 * 4, "n_heads": 32}
        pp_cfg = {"B": 32768, "D": 16384}

        for _ in range(warmup):
            if task == "tp":
                tensor_parallelism_main(rank, world_size, input=None, config=tp_cfg)
            else:
                pipeline_parallelism_main(rank, world_size, input=None, config=pp_cfg, num_micro_batches=1024)

        dist.barrier()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            if task == "tp":
                tensor_parallelism_main(rank, world_size, input=None, config=tp_cfg)
            else:
                pipeline_parallelism_main(rank, world_size, input=None, config=pp_cfg, num_micro_batches=1024)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dist.barrier()
        dt = (time.perf_counter() - t0) / iters
        if rank == 0:
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
            print(f"[BENCH] {task.upper()} | world_size={world_size} | avg_time={dt:.4f}s | peak_mem={peak_gb:.2f}GB")
    finally:
        dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify & benchmark TP and PP implementations.")
    parser.add_argument("--mode", type=str, choices=["accuracy", "benchmark"], default="accuracy")
    parser.add_argument("--task", type=str, choices=["both", "tp", "pp"], default="both")
    parser.add_argument("--data_dir", type=str, default="/ai/data/3-parallel-data")
    parser.add_argument("--world_size", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iters", type=int, default=3)
    args = parser.parse_args()

    tasks = ["tp", "pp"] if args.task == "both" else [args.task]
    if args.mode == "accuracy":
        data_dir = Path(args.data_dir)
        for idx, task in enumerate(tasks):
            ref_file = data_dir / ("attention_block_fp32.npz" if task == "tp" else "mlp_fp32.npz")
            out_file = Path(f"{YOUR_NAME}_{task}.npz")
            mp.spawn(
                _acc_worker,
                args=(args.world_size, task, str(ref_file), str(out_file), 29810 + idx),
                nprocs=args.world_size,
                join=True,
            )
            _check_npz_accuracy(ref_file, out_file, task.upper())
    else:
        for idx, task in enumerate(tasks):
            mp.spawn(
                _bench_worker,
                args=(args.world_size, task, args.warmup, args.iters, 29820 + idx),
                nprocs=args.world_size,
                join=True,
            )


if __name__ == "__main__":
    main()
