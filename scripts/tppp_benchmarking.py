#!/usr/bin/env python3
"""Official Assignment 3 TP/PP benchmark harness (from doc/assignment3.md)."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
import torch.multiprocessing as mp

CONFIG = {
    "tp": {"B": 16, "T": 2048, "d_model": 8192, "d_ff": 32768, "n_heads": 32},
    "pp": {"B": 65536, "D": 16384},
}
FILES = {"tp": "attention_block_fp32.npz", "pp": "mlp_fp32.npz"}
TIERS = [(1e-3, 1.0), (1e-2, 0.7), (1e-1, 0.4)]


def worker(rank, submission, task, mode, reference, result, trial_dir):
    torch.cuda.set_device(rank)
    sys.path.insert(0, str(Path(submission).parent))
    spec = importlib.util.spec_from_file_location("student_submission", submission)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    inputs = None
    config = None
    if mode == "accuracy":
        with np.load(reference, allow_pickle=False) as z:
            inputs = {k: torch.from_numpy(z[k]) for k in z.files if k != "out" and not k.endswith("_grad")}
        os.environ["TPPP_RESULT_PATH"] = result
    else:
        config = dict(CONFIG[task])
        os.environ.pop("TPPP_RESULT_PATH", None)
    fn = getattr(module, "tensor_parallelism_main" if task == "tp" else "pipeline_parallelism_main")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    directory = Path(trial_dir)
    (directory / f"ready-{rank}").touch()
    while not all((directory / f"ready-{r}").exists() for r in range(2)):
        time.sleep(0.01)
    start = time.perf_counter()
    if task == "tp":
        fn(rank, 2, inputs, config)
    else:
        fn(rank, 2, inputs, config, num_micro_batches=4 if mode == "accuracy" else 1024)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    stats = {
        "rank": rank,
        "seconds": elapsed,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    }
    (directory / f"rank-{rank}.json").write_text(json.dumps(stats))


def launch(args, task, mode, directory):
    directory.mkdir(parents=True, exist_ok=False)
    result = directory / "student_result.npz"
    reference = Path(args.data_dir).resolve() / FILES[task]
    env = os.environ.copy()
    env["MASTER_ADDR"] = "127.0.0.1"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        env["MASTER_PORT"] = str(sock.getsockname()[1])
    env.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        str(Path(args.student_file).resolve()),
        task,
        mode,
        str(reference),
        str(result),
        str(directory),
    ]
    with (directory / "process.log").open("w") as log:
        proc = subprocess.Popen(
            cmd, env=env, cwd=directory, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            rc = proc.wait(timeout=args.timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            raise
    if rc:
        raise RuntimeError(f'Worker exit {rc}; see {directory / "process.log"}')
    ranks = [json.loads((directory / f"rank-{r}.json").read_text()) for r in range(2)]
    return {"seconds": max(r["seconds"] for r in ranks), "ranks": ranks}, result


def compare(reference, result):
    details = {}
    with np.load(reference, allow_pickle=False) as ref, np.load(result, allow_pickle=False) as got:
        keys = sorted(k for k in ref.files if k == "out" or k.endswith("_grad"))
        if not keys:
            raise ValueError("No reference outputs")
        for key in keys:
            a = ref[key]
            if key not in got.files:
                details[key] = {"coefficient": 0.1, "error": "missing"}
                continue
            b = got[key]
            if a.shape != b.shape or b.dtype != np.float32:
                details[key] = {"coefficient": 0.1, "error": "shape or dtype mismatch"}
                continue
            coefficient = 0.1
            passed = {str(t): True for t, _ in TIERS}
            max_abs = 0.0
            af, bf = a.reshape(-1), b.reshape(-1)
            for i in range(0, af.size, 1_000_000):
                x, y = af[i : i + 1_000_000], bf[i : i + 1_000_000]
                if not np.isfinite(x).all() or not np.isfinite(y).all():
                    passed = {str(t): False for t, _ in TIERS}
                    max_abs = None
                    break
                max_abs = max(max_abs, float(np.max(np.abs(y.astype(np.float64) - x))))
                for tol, _ in TIERS:
                    passed[str(tol)] &= bool(np.allclose(y, x, rtol=0.0, atol=tol))
            for tol, score in TIERS:
                if passed[str(tol)]:
                    coefficient = score
                    break
            details[key] = {"coefficient": coefficient, "allclose": passed, "max_abs_error": max_abs}
    return {
        "precision_coefficient": statistics.mean(d["coefficient"] for d in details.values()),
        "per_tensor": details,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--student-file", required=True)
    p.add_argument("--data-dir", default="/data/3-parallel-data")
    p.add_argument("--output-dir", default="/mnt/mnt/zjdx/data/intermediate/tppp-results")
    p.add_argument("--task", choices=["tp", "pp", "both"], default="both")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--timeout", type=int, default=900, help="seconds per trial, including startup")
    p.add_argument("--skip-accuracy", action="store_true")
    p.add_argument("--skip-performance", action="store_true")
    args = p.parse_args()
    if args.warmup < 0 or args.repeats < 1 or args.timeout < 1 or (args.skip_accuracy and args.skip_performance):
        p.error("invalid trial settings")
    if os.geteuid() == 0:
        p.error("Do not execute student submissions as root; use an unprivileged evaluation account.")
    if not Path(args.student_file).is_file():
        p.error("student file not found")
    if torch.cuda.device_count() != 2:
        p.error("Expose exactly two GPUs using CUDA_VISIBLE_DEVICES")
    base = Path(args.output_dir).resolve()
    base.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=Path(args.student_file).stem + "-", dir=base))
    report = {
        "student_file": str(Path(args.student_file).resolve()),
        "world_size": 2,
        "gpus": [torch.cuda.get_device_name(i) for i in range(2)],
        "results": {},
        "timing_scope": "max of two rank worker wall times; setup/init/forward/backward/cleanup included; fresh processes each trial",
        "accuracy_rule": "mean per-output tensor coefficient; atol=tolerance, rtol=0",
    }

    def save():
        (out / "benchmark_report.json").write_text(json.dumps(report, indent=2, allow_nan=False))

    for task in ["tp", "pp"] if args.task == "both" else [args.task]:
        record = report["results"][task] = {}
        if not args.skip_accuracy:
            try:
                stats, result = launch(args, task, "accuracy", out / f"{task}-accuracy")
                record["accuracy"] = {"status": "ok", **compare(Path(args.data_dir) / FILES[task], result), "trial": stats}
            except Exception as e:
                record["accuracy"] = {"status": "failed", "error": str(e)}
            save()
        if not args.skip_performance:
            trials = []
            warmups = []
            try:
                for i in range(args.warmup + args.repeats):
                    stats, _ = launch(args, task, "performance", out / f"{task}-perf-{i}")
                    (warmups if i < args.warmup else trials).append(stats)
                    print(task, i, stats, flush=True)
                record["performance"] = {
                    "status": "ok",
                    "config": CONFIG[task],
                    "num_micro_batches": 1024 if task == "pp" else None,
                    "median_seconds": statistics.median(t["seconds"] for t in trials),
                    "warmups": warmups,
                    "trials": trials,
                }
            except Exception as e:
                record["performance"] = {"status": "failed", "error": str(e), "trials": trials, "warmups": warmups}
            save()
    print(json.dumps(report, indent=2))
    print("Report:", out / "benchmark_report.json")
    return int(any(v["status"] == "failed" for r in report["results"].values() for v in r.values()))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        mp.spawn(worker, args=tuple(sys.argv[2:]), nprocs=2, join=True)
    else:
        sys.exit(main())
