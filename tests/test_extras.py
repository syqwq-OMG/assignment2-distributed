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
    """End-to-end 2-process CPU smoke test of scripts/train_distributed.py verifying logs & SwanLab JSONL output."""
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    out_dir = tmp_path / f"run_{parallel_mode}"
    swan_dir = out_dir / "swanlog"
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
        "--swanlab_logdir",
        str(swan_dir),
        "--no-use_swanlab",
        "--model_size",
        "tiny",
        "--vocab_size",
        "128",
        "--context_length",
        "32",
        "--valid_seqs",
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

    swan_jsonl_files = list(swan_dir.glob("training-*.jsonl"))
    assert len(swan_jsonl_files) == 1, f"Expected 1 SwanLab JSONL file, got {swan_jsonl_files}"
    swan_records = [
        json.loads(line) for line in swan_jsonl_files[0].read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    events = [r["event"] for r in swan_records]
    assert events[0] == "initialization"
    assert events[1] == "training_start"
    assert events[-1] == "training_finish"
    assert events.count("train") == 4
    assert events.count("validation") == 2


def test_swanlab_config_lifecycle(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """Verify swanlab_config init, define_metric, timer, train/val logging, and finish against mocked swanlab."""
    import argparse
    import types

    from cs336_systems import swanlab_config

    calls: dict[str, list] = {"init": [], "define_metric": [], "log": [], "finish": []}

    fake_swanlab = types.SimpleNamespace(
        __version__="0.10.6",
        init=lambda **kw: calls["init"].append(kw) or {"mock_run": True},
        define_metric=lambda name, x_axis=None: calls["define_metric"].append((name, x_axis)),
        log=lambda data, step=None: calls["log"].append((dict(data), step)),
        finish=lambda: calls["finish"].append(True),
    )
    monkeypatch.setattr(swanlab_config, "swanlab", fake_swanlab)

    parser = argparse.ArgumentParser()
    swanlab_config.add_swanlab_args(parser)
    args = parser.parse_args(
        [
            "--use_swanlab",
            "--swanlab_project",
            "Assignment3-DDP",
            "--swanlab_run_name",
            "unit-test-run",
            "--swanlab_mode",
            "offline",
            "--swanlab_logdir",
            str(tmp_path),
            "--eval_interval",
            "100",
            "--valid_seqs",
            "256",
        ]
    )
    args.vocab_size = 50257
    args.context_length = 4096
    args.seqlen = 4096
    args.d_model = 1600
    args.batch_size = 64

    model = nn.Linear(16, 32, bias=False)
    run = swanlab_config.init_swanlab(args=args, model=model)
    assert run == {"mock_run": True}
    assert len(calls["init"]) == 1
    assert calls["init"][0]["project"] == "Assignment3-DDP"
    assert calls["init"][0]["experiment_name"] == "unit-test-run"
    assert calls["init"][0]["mode"] == "offline"
    assert calls["init"][0]["on_online_error"] == "offline"
    assert calls["init"][0]["config"]["num_parameters"] == 512
    assert len(calls["define_metric"]) == 6

    swanlab_config.start_training_timer(elapsed_offset=12.5)
    assert swanlab_config.get_elapsed_time() >= 12.5
    assert not swanlab_config.training_budget_exceeded()

    swanlab_config.log_training_metrics(
        run,
        iteration=10,
        loss=3.25,
        learning_rate=3e-4,
        grad_norm=1.12,
        **{"train/tok_per_sec": 50000.0},
    )
    swanlab_config.log_validation_metrics(
        run,
        iteration=10,
        val_loss=3.10,
        val_shape=(256, 4096),
        valid_seqs=256,
        valid_tokens=256 * 4096,
        **{"val/last8_avg_loss": 3.10},
    )
    swanlab_config.finish_swanlab(run)

    assert [step for _, step in calls["log"]] == [0, 1]
    assert calls["log"][0][0]["train/grad_norm"] == pytest.approx(1.12)
    assert calls["log"][1][0]["val/config_valid"] == 1
    assert calls["log"][1][0]["val/within_budget"] == 1
    assert len(calls["finish"]) == 1

    log_path = swanlab_config.get_local_log_file()
    assert log_path is not None and log_path.exists()
    recs = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["event"] for r in recs] == ["initialization", "training_start", "train", "validation", "training_finish"]


def test_chunked_linear_ce_with_logit_softcap():
    """Verify ChunkedLinearCrossEntropy forward & backward match reference with Gemma-2 logit softcap."""
    torch.manual_seed(1)
    B, T, D, V = 2, 13, 24, 64
    cap = 20.0
    h1 = torch.randn(B, T, D, requires_grad=True)
    w1 = torch.randn(V, D, requires_grad=True)
    targets = torch.randint(0, V, (B, T))

    h2 = h1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)

    ref_logits = cap * torch.tanh(F.linear(h1, w1) / cap)
    ref_loss = F.cross_entropy(ref_logits.reshape(-1, V), targets.reshape(-1))
    ref_loss.backward()

    chunk_loss = ChunkedLinearCrossEntropy.apply(h2, w2, targets, 5, -100, cap)
    chunk_loss.backward()

    torch.testing.assert_close(chunk_loss, ref_loss, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(h2.grad, h1.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(w2.grad, w1.grad, rtol=1e-5, atol=1e-5)


def test_normuon_and_ema_and_prefetcher():
    """Verify NorMuon step, EmaWeights averaged() swap/restore, and AsyncBatchPrefetcher disjoint rank shards."""
    import numpy as np

    from cs336_systems.optimizers import AsyncBatchPrefetcher, EmaWeights, NorMuon

    torch.manual_seed(0)
    layer1 = nn.Linear(16, 32, bias=False)
    layer2 = nn.Linear(16, 32, bias=False)
    opt = NorMuon(list(layer1.parameters()) + list(layer2.parameters()), lr=1e-2, weight_decay=0.1, cautious_wd=True)

    x = torch.randn(4, 16)
    loss0 = (layer1(x) + layer2(x)).pow(2).mean()
    loss0.backward()
    opt.step()
    opt.zero_grad()

    loss1 = (layer1(x) + layer2(x)).pow(2).mean()
    assert loss1.item() < loss0.item()

    # EMA swap & restore
    ema = EmaWeights(layer1, decay=0.5)
    orig_w = layer1.weight.detach().clone()
    with torch.no_grad():
        layer1.weight.add_(2.0)
    updated_w = layer1.weight.detach().clone()
    ema.update()
    with ema.averaged():
        torch.testing.assert_close(layer1.weight, 0.5 * orig_w + 0.5 * updated_w, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(layer1.weight, updated_w, rtol=1e-6, atol=1e-6)

    # Disjoint shuffled rank shards
    data = np.arange(2048, dtype=np.uint16)
    p0 = AsyncBatchPrefetcher(data, batch_size=2, context_length=16, device=torch.device("cpu"), rank=0, world_size=2, seed=7, sampling="shuffled")
    p1 = AsyncBatchPrefetcher(data, batch_size=2, context_length=16, device=torch.device("cpu"), rank=1, world_size=2, seed=7, sampling="shuffled")
    x0, y0 = p0.next_batch()
    x1, y1 = p1.next_batch()
    assert x0.shape == (2, 16) and y0.shape == (2, 16)
    torch.testing.assert_close(y0, x0 + 1)
    torch.testing.assert_close(y1, x1 + 1)
    assert set(x0[:, 0].tolist()).isdisjoint(set(x1[:, 0].tolist()))
    p0.close()
    p1.close()
