"""Verification tests for from-scratch Tensor Parallelism (AttentionBlock) & Pipeline Parallelism (EightLayerMLP)."""

from __future__ import annotations

import ast
import math
import os
import pathlib

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

from cs336_systems.tppp import pipeline_parallelism_main, tensor_parallelism_main


# =============================================================================
# Reference Base Models copied verbatim from doc/assignment3.md
# =============================================================================
class RefMultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, bias: bool = False):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, d_model, bias=bias)
        self.v_proj = nn.Linear(d_model, d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, D = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2).contiguous()
        k = self.k_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2).contiguous()
        v = self.v_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2).contiguous()
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        if attn_mask is not None:
            scores = scores + attn_mask
        scores = scores - scores.amax(dim=-1, keepdim=True)
        attn = F.softmax(scores, dim=-1)
        y = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(y)


class RefFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, bias: bool = False):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff, bias=bias)
        self.fc2 = nn.Linear(d_ff, d_model, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class RefAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, bias: bool = False):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.attn = RefMultiHeadAttention(d_model, n_heads, bias=bias)
        self.ffn = RefFFN(d_model, d_ff, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class RefEightLayerMLP(nn.Module):
    def __init__(self, d_hidden: int, n_layers: int = 8, bias: bool = False):
        super().__init__()
        self.linears = nn.ModuleList([nn.Linear(d_hidden, d_hidden, bias=bias) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for linear in self.linears:
            x = F.gelu(linear(x))
        return x


def test_tppp_no_forbidden_imports():
    """Verify cs336_systems/tppp.py strictly avoids torch.nn and torch.nn.functional."""
    src_path = pathlib.Path(__file__).resolve().parent.parent / "cs336_systems" / "tppp.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("torch.nn"), f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("torch.nn"), f"Forbidden import from: {mod}"


def _run_tp_worker(rank: int, world_size: int, input_dict: dict | None, config: dict | None, out_path: str, port: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        tensor_parallelism_main(rank, world_size, input=input_dict, config=config, output_path=out_path)
    finally:
        dist.barrier()
        dist.destroy_process_group()


def _run_pp_worker(
    rank: int,
    world_size: int,
    input_dict: dict | None,
    config: dict | None,
    num_micro_batches: int,
    out_path: str,
    port: int,
):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        pipeline_parallelism_main(
            rank,
            world_size,
            input=input_dict,
            config=config,
            num_micro_batches=num_micro_batches,
            output_path=out_path,
        )
    finally:
        dist.barrier()
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
def test_tensor_parallelism_accuracy(world_size: int, tmp_path: pathlib.Path):
    torch.manual_seed(2025)
    B, T, d_model, d_ff, n_heads = 2, 16, 256, 512, 4  # d_head = 64 -> inferred automatically as d_model // 64
    block = RefAttentionBlock(d_model, n_heads, d_ff, bias=False)
    x = torch.randn(B, T, d_model, requires_grad=True)

    out_ref = block(x)
    loss_ref = out_ref.sum()
    loss_ref.backward()

    input_dict = {"x": x.detach().clone()}
    expected = {"out": out_ref.detach().numpy()}
    for name, p in block.named_parameters():
        input_dict[name] = p.detach().clone()
        expected[f"{name}_grad"] = p.grad.detach().numpy()

    out_npz = str(tmp_path / f"tp_w{world_size}.npz")
    port = 29600 + world_size
    mp.spawn(_run_tp_worker, args=(world_size, input_dict, None, out_npz, port), nprocs=world_size, join=True)

    got = np.load(out_npz)
    for key, exp_arr in expected.items():
        assert key in got, f"Missing key {key} in TP output npz"
        got_arr = got[key]
        assert got_arr.dtype == np.float32, f"{key} dtype {got_arr.dtype} != float32"
        assert got_arr.shape == exp_arr.shape, f"{key} shape {got_arr.shape} != {exp_arr.shape}"
        np.testing.assert_allclose(got_arr, exp_arr, rtol=1e-4, atol=1e-4, err_msg=f"TP mismatch on {key}")


def test_tensor_parallelism_config_mode(tmp_path: pathlib.Path):
    world_size = 2
    cfg = {"B": 2, "T": 16, "d_model": 128, "d_ff": 256, "n_heads": 4}
    out_npz = str(tmp_path / "tp_cfg.npz")
    mp.spawn(_run_tp_worker, args=(world_size, None, cfg, out_npz, 29620), nprocs=world_size, join=True)
    assert not pathlib.Path(out_npz).exists()


@pytest.mark.parametrize(
    "world_size,num_micro_batches",
    [(2, 4), (4, 8), (4, 2)],
)
def test_pipeline_parallelism_accuracy(world_size: int, num_micro_batches: int, tmp_path: pathlib.Path):
    torch.manual_seed(2025)
    B, D = 16, 128
    mlp = RefEightLayerMLP(d_hidden=D, n_layers=8, bias=False)
    x = torch.randn(B, D, requires_grad=True)

    out_ref = mlp(x)
    loss_ref = out_ref.sum() * 1e3
    loss_ref.backward()

    input_dict = {"x": x.detach().clone()}
    expected = {"out": out_ref.detach().numpy()}
    for name, p in mlp.named_parameters():
        input_dict[name] = p.detach().clone()
        expected[f"{name}_grad"] = p.grad.detach().numpy()

    out_npz = str(tmp_path / f"pp_w{world_size}_m{num_micro_batches}.npz")
    port = 29630 + world_size * 10 + num_micro_batches
    mp.spawn(
        _run_pp_worker,
        args=(world_size, input_dict, None, num_micro_batches, out_npz, port),
        nprocs=world_size,
        join=True,
    )

    got = np.load(out_npz)
    for key, exp_arr in expected.items():
        assert key in got, f"Missing key {key} in PP output npz"
        got_arr = got[key]
        assert got_arr.dtype == np.float32, f"{key} dtype {got_arr.dtype} != float32"
        assert got_arr.shape == exp_arr.shape, f"{key} shape {got_arr.shape} != {exp_arr.shape}"
        np.testing.assert_allclose(got_arr, exp_arr, rtol=1e-4, atol=1e-4, err_msg=f"PP mismatch on {key}")


def test_pipeline_parallelism_config_mode(tmp_path: pathlib.Path):
    world_size = 2
    cfg = {"B": 32, "D": 64}
    out_npz = str(tmp_path / "pp_cfg.npz")
    mp.spawn(_run_pp_worker, args=(world_size, None, cfg, 8, out_npz, 29690), nprocs=world_size, join=True)
    assert not pathlib.Path(out_npz).exists()
