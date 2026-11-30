"""Extra tests for DDPBucketed (including grad accum / no_sync), ChunkedLinearCrossEntropy, and training smoke run."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
from copy import deepcopy

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

from cs336_systems.ddp import DDPBucketed
from cs336_systems.fused_ops import ChunkedLinearCrossEntropy, ChunkedLMHead
from tests.common import FIXTURES_PATH, ToyModel, ToyModelWithTiedWeights


def test_chunked_linear_cross_entropy_equivalence():
    torch.manual_seed(0)
    B, T, D, V = 2, 17, 32, 100
    h1 = torch.randn(B, T, D, requires_grad=True)
    w1 = torch.randn(V, D, requires_grad=True)
    targets = torch.randint(0, V, (B, T))

    h2 = h1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)

    ref_logits = F.linear(h1, w1)
    ref_loss = F.cross_entropy(ref_logits.reshape(-1, V), targets.reshape(-1))
    ref_loss.backward()

    chunk_loss = ChunkedLinearCrossEntropy.apply(h2, w2, targets, 7)
    chunk_loss.backward()

    torch.testing.assert_close(chunk_loss, ref_loss, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(h2.grad, h1.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(w2.grad, w1.grad, rtol=1e-5, atol=1e-5)

    # Test ChunkedLMHead wrapper
    head = ChunkedLMHead(D, V, chunk_size=7)
    with torch.no_grad():
        head.weight.copy_(w1.detach())
    h3 = h1.detach().clone().requires_grad_(True)
    head.set_targets(targets)
    loss3 = head(h3)
    loss3.backward()
    torch.testing.assert_close(loss3, ref_loss, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(h3.grad, h1.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(head.weight.grad, w1.grad, rtol=1e-5, atol=1e-5)


def _ddp_bucketed_worker(rank: int, world_size: int, model_cls, grad_accum: int, port: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(rank)
        ref_model = model_cls()
        ddp_model = DDPBucketed(deepcopy(ref_model), bucket_size_mb=0.0005)  # force multiple buckets

        all_x = torch.load(FIXTURES_PATH / "ddp_test_data.pt")
        all_y = torch.load(FIXTURES_PATH / "ddp_test_labels.pt")
        local_bs = all_x.size(0) // world_size
        micro_bs = local_bs // grad_accum

        loss_fn = nn.MSELoss()
        ref_opt = torch.optim.SGD(ref_model.parameters(), lr=0.1)
        ddp_opt = torch.optim.SGD(ddp_model.parameters(), lr=0.1)

        for step in range(3):
            ref_opt.zero_grad()
            ddp_opt.zero_grad()

            ref_loss = loss_fn(ref_model(all_x), all_y)
            ref_loss.backward()
            ref_opt.step()

            offset = rank * local_bs
            for m in range(grad_accum):
                s = offset + m * micro_bs
                e = s + micro_bs
                is_last = m == grad_accum - 1
                if is_last:
                    loss = loss_fn(ddp_model(all_x[s:e]), all_y[s:e]) / grad_accum
                    loss.backward()
                else:
                    with ddp_model.no_sync():
                        loss = loss_fn(ddp_model(all_x[s:e]), all_y[s:e]) / grad_accum
                        loss.backward()

            ddp_model.finish_gradient_synchronization()
            ddp_opt.step()

            if rank == 0:
                for p_ref, p_ddp in zip(ref_model.parameters(), ddp_model.parameters()):
                    torch.testing.assert_close(p_ddp, p_ref, rtol=1e-4, atol=1e-4)
    finally:
        dist.barrier()
        dist.destroy_process_group()


@pytest.mark.parametrize("model_cls", [ToyModel, ToyModelWithTiedWeights])
@pytest.mark.parametrize("grad_accum", [1, 2])
def test_ddp_bucketed_and_grad_accum(model_cls, grad_accum: int):
    world_size = 2
    port = 29700 + (0 if model_cls is ToyModel else 10) + grad_accum
    mp.spawn(_ddp_bucketed_worker, args=(world_size, model_cls, grad_accum, port), nprocs=world_size, join=True)


@pytest.mark.parametrize("parallel_mode", ["fsdp", "ddp_zero1"])
def test_train_distributed_smoke(parallel_mode: str, tmp_path: pathlib.Path):
    """End-to-end 2-process CPU smoke test of scripts/train_distributed.py verifying logs & validation output."""
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    out_dir = tmp_path / f"run_{parallel_mode}"
    port = 29750 if parallel_mode == "fsdp" else 29760
    cmd = [
        sys.executable,
        str(repo_root / "scripts" / "train_distributed.py"),
        "--cpu",
        "--nproc",
        "2",
        "--master_port",
        str(port),
        "--synthetic_data",
        "--output_dir",
        str(out_dir),
        "--model_size",
        "tiny",
        "--vocab_size",
        "128",
        "--context_length",
        "32",
        "--num_valid_seqs",
        "8",
        "--eval_micro_batch_size",
        "2",
        "--parallel_mode",
        parallel_mode,
        "--dtype",
        "fp32",
        "--attn_backend",
        "sdpa",
        "--activation_checkpointing",
        "block",
        "--micro_batch_size",
        "2",
        "--grad_accum_steps",
        "2",
        "--max_iters",
        "4",
        "--warmup_iters",
        "2",
        "--eval_interval",
        "2",
        "--log_interval",
        "1",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"train_distributed.py failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    log_file = out_dir / "train.log"
    metrics_file = out_dir / "metrics.jsonl"
    assert log_file.exists(), "Missing train.log"
    assert metrics_file.exists(), "Missing metrics.jsonl"

    log_text = log_file.read_text(encoding="utf-8")
    assert "grad_norm=" in log_text
    assert "val_data_shape=(8, 32)" in log_text
    assert "val_loss=" in log_text

    records = [json.loads(line) for line in metrics_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    train_recs = [r for r in records if r["type"] == "train"]
    valid_recs = [r for r in records if r["type"] == "valid"]
    assert len(train_recs) == 4
    assert len(valid_recs) == 2
    assert valid_recs[-1]["val_data_shape"] == [8, 32]
