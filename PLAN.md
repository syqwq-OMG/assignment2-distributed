# Assignment 3 & CS336 Distributed Systems Implementation Plan

## 1. Environment & Target Hardware Analysis

Based on [doc/topo-table.md](doc/topo-table.md), [doc/assignment3.md](doc/assignment3.md), and [doc/cs336_assignment2_systems.pdf](doc/cs336_assignment2_systems.pdf):

- **Server Topology**: 8-GPU single node with full-mesh **NV12** (12 bonded NVLinks / NVSwitch) between every GPU pair.
  - **NUMA 0**: GPU0–GPU3, CPU affinity `0-31,64-95`.
  - **NUMA 1**: GPU4–GPU7, CPU affinity `32-63,96-127`.
- **Resource Constraint**: Course allocation currently provides **2 GPUs** (e.g., `CUDA_VISIBLE_DEVICES=0,1` on the same NUMA node over NV12). All code is designed to run optimally on **2 GPUs** and scale transparently to **4+ GPUs** (`world_size` parameterized).
- **Local Development**: macOS CPU environment (no CUDA locally). All distributed logic will be verified locally using `torch.distributed` with the `gloo` backend, while GPU-specific paths (`nccl`, Triton kernels, BF16/TF32) are written cleanly with automatic backend detection and ready for tuning on the server.

---

## 2. Architecture & Design Decisions

### 2.1 Parallelism Strategy Selection (Tunable on Server)

| Workload | Recommended 2-GPU Strategy | Alternative / Fallback | Rationale |
| :--- | :--- | :--- | :--- |
| **OWT 8h LLM Training (`xl` / `2.7B`, `seqlen=4096`)** | **FSDP (ZeRO-3, BF16 compute, FP32 master weights, 2-layer prefetch)** or **Bucketed DDP + ZeRO-1 (`ShardedOptimizer`)** | `ddp_bucketed`, `ddp_individual` | NV12 NVLink gives high intra-node bandwidth. For 2.7B at `seqlen=4096`, FSDP halves parameter, gradient, and optimizer memory so larger micro-batches fit without heavy activation checkpointing; on 80GB GPUs where weights easily fit, `ddp_zero1` avoids forward/backward weight all-gather overhead. Both are supported via `--parallel_mode`. |
| **TP Benchmark (`AttentionBlock`, `d_model=8192, d_ff=32768`)** | **Megatron-LM Column/Row Tensor Parallelism** + **Tiled FlashAttention-2** | Pure tensor-math attention (CPU fallback) | Only 2 `all_reduce`s per forward pass and 2 `all_reduce`s per backward pass (overlapped with `dW` matmuls). Tiled FlashAttention avoids materializing `[B, H/P, T, T]` attention matrices (saving ~17 GB total) and speeds up attention 5–10x. |
| **PP Benchmark (`EightLayerMLP`, `B=32768, D=16384, M=1024`)** | **1F1B Pipeline Parallelism** with async `batch_isend_irecv` + optional micro-batch coalescing | Standard GPipe / exact `M` micro-batches | 1F1B caps in-flight activations at `world_size - rank` (~32 MB vs 16.4 GB for GPipe). Coalescing tiny `mb=32` micro-batches (e.g., to `mb=256`) keeps `16384x16384` GEMMs compute-bound instead of weight-bandwidth-bound while maintaining <2% pipeline bubble. |

### 2.2 Precision / Quantization Strategy

1. **Distributed LLM Training (Part 1 — 15 pts)**:
   - **BF16 Mixed Precision** (`torch.bfloat16` compute & communication + **FP32 master weights**, FP32 RMSNorm/softmax/cross-entropy/optimizer states) + TF32 enabled for any FP32 matmuls (`torch.set_float32_matmul_precision('high')`).
   - BF16 matches FP32 dynamic range (no NaN/loss scaling instability), halves communication volume over NVLink, cuts activation memory by 2x, and unlocks full Tensor Core throughput while preserving convergence quality for minimal validation loss.
2. **TP & PP Backward Benchmark (Part 2 — 10 pts)**:
   - Must use the **same dtype** for both accuracy evaluation (against FP32 reference, `1e-3` threshold for `1.0x` accuracy multiplier) and efficiency benchmarking.
   - Defaulting to **FP32 tensors with TF32 Tensor Cores enabled** (`allow_tf32=True`, toggleable to strict FP32 or BF16 via a single top-level config constant so it can be benchmarked/verified in seconds on the target GPU against `/ai/data/3-parallel-data/*.npz`).
   - Why TF32 over BF16 by default? BF16 mantissa precision (`~7.8e-3`) risks exceeding `1e-3` across 8 chained MLP layers or large-magnitude LayerNorm gradients (`~4000`), dropping the accuracy multiplier from `1.0` to `0.7`/`0.4`. TF32 gives 10-bit mantissa + FP32 accumulation + ~4–8x GEMM speedup on Ampere/Hopper/Blackwell.

### 2.3 CS336 Leaderboard-Inspired Optimizations

1. **Custom Triton FlashAttention-2** (Forward + 2-Pass Atomic-Free Backward):
   - Causal masking with early block exit and separate unmasked off-diagonal vs. diagonal tiles.
   - Two-pass backward (`dK/dV` kernel + `dQ` kernel) eliminating cross-block atomics.
2. **Chunked Linear + Cross-Entropy Loss**:
   - Avoids materializing the full `[B, 4096, vocab_size]` logits tensor in FP32 (~820 MB per sequence at `vocab_size=50257`), computing exact cross-entropy and gradients chunk-by-chunk over sequence tokens.
3. **Bucketed Overlapped DDP + `no_sync()` Gradient Accumulation**:
   - Reverse-order parameter bucketing (`bucket_size_mb=25`) with async `all_reduce` launched via `register_post_accumulate_grad_hook`, plus `no_sync()` to skip communication on intermediate gradient-accumulation micro-steps.
4. **FSDP with 2-Layer-Ahead Prefetching & BF16 Communication**:
   - Prefetches layer `i` immediately after layer `i-2` finishes, frees unsharded parameters right after use, and communicates in `compute_dtype` while keeping FP32 master weights and gradients.
5. **Time-Aware Warmup-Stable-Decay (WSD) / Cosine LR Schedule**:
   - For the 8-hour wall-clock training budget, tracks elapsed time and smoothly executes LR cooldown in the final 15% of the 8-hour window so validation loss always reaches its minimum before stopping, maximizing the average of the last 8 validation losses.
6. **`torch.compile` + Fused AdamW + Selective Activation Checkpointing**:
   - All toggleable via CLI flags for fast server-side tuning.

---

## 3. Implementation Roadmap

### Phase 1: CS336 Core Systems Modules (`cs336_systems/` + `tests/adapters.py`)
- [x] `cs336_systems/flash_attention.py`:
  - `FlashAttentionPyTorch` (`torch.autograd.Function`): tiled online-softmax forward + recomputed backward (`D = rowsum(O * dO)`), `is_causal` support.
  - `FlashAttentionTriton` (`torch.autograd.Function`): Triton forward kernel (`tl.make_block_ptr`, FP32 accumulators, causal early exit) + 2-pass Triton backward kernel (Algorithm 2) + PyTorch fallback.
- [x] `cs336_systems/ddp.py`:
  - `DDPIndividualParameters`: parameter/buffer broadcast from rank 0, tied-weight deduplication, async per-param `all_reduce` in backward hooks, `finish_gradient_synchronization()`, `no_sync()`.
  - `DDPBucketed`: reverse-order bucket packing, contiguous flat gradient buffers, async per-bucket `all_reduce`, `finish_gradient_synchronization()`, `no_sync()`.
- [x] `cs336_systems/sharded_optimizer.py`:
  - `ShardedOptimizer(torch.optim.Optimizer)`: greedy numel-balanced parameter sharding across ranks, `add_param_group` support, tied-weight handling, LR/hyperparam syncing, post-step broadcast of updated weights.
- [x] `cs336_systems/fsdp.py`:
  - `FSDP(nn.Module)`: shards `Linear` and `Embedding` layers along dim 0 (with padding if needed), replicates norms, 2-layer-ahead prefetching in forward & backward, frees gathered weights after use, `compute_dtype` mixed precision with FP32 master weights & grads, native `all_gather_into_tensor`/`reduce_scatter_tensor` on NCCL with `gloo`-safe fallback, activation checkpointing compatibility, `finish_gradient_synchronization()`, `gather_full_params()`, `no_sync()`.
- [x] `tests/adapters.py`: Connect all 8 adapter functions.

### Phase 2: Distributed LLM Training on OpenWebText (Assignment 3 Part 1)
- [x] `cs336_systems/fused_ops.py`:
  - `ChunkedLinearCrossEntropy` & `ChunkedLMHead`: memory-efficient chunked LM-head + cross-entropy autograd function (FSDP-compatible).
  - `optimize_transformer_lm`: swaps attention with Triton FA2 / PyTorch Flash SDPA, adds optional activation checkpointing (`block`/`half`) and `torch.compile`.
- [x] `cs336_systems/swanlab_config.py`:
  - Implements the official SwanLab logging & 8-hour training timer interface from `doc/assignment3.md` (`init_swanlab`, `start_training_timer`, `get_elapsed_time`, `get_remaining_time`, `training_budget_exceeded`, `log_training_metrics`, `log_validation_metrics`, `finish_swanlab`, `add_swanlab_args`) with local JSONL telemetry (`training-*.jsonl`) and online/offline fallback.
- [x] `scripts/prepare_owt.py`:
  - Downloads (optional) and tokenizes `owt_train.txt` and `owt_valid.txt` using GPT-2 BPE (`tiktoken`) or byte-level/custom vocab into memory-mapped `.bin` files (`uint16`).
- [x] `scripts/train_distributed.py`:
  - Full multi-GPU training script (`torchrun` or `mp.spawn`) for `xl` / `2.7B` models at `seqlen=4096`.
  - Validation on fixed `256` sequences × `4096` tokens (~1M tokens), logging validation tensor shape & loss and tracking the last-8 validation loss average.
  - Detailed structured logging to file (`train.log` + `metrics.jsonl`) containing wall-clock time, elapsed time, step, loss, `grad_norm`, LR, throughput, GPU memory, and validation details.
  - Time-aware LR decay (`--max_time_hours 8.0`), checkpoint save/resume, NUMA CPU affinity binding.
- [x] `scripts/launch_train.sh`:
  - Preconfigured 2-GPU and 4-GPU launch commands with recommended NCCL settings and server tuning checklist.

### Phase 3: From-Scratch TP & PP Backward Implementation (Assignment 3 Part 2)
- [x] `cs336_systems/tppp.py` (self-contained, copy directly to `/ai/data/hw3/{group_name}.py`):
  - **Strict rule compliance**: 100% from-scratch manual forward and backward using only primitive tensor ops (and optional custom Triton kernels on CUDA). **Zero** `torch.nn`, **zero** `torch.nn.functional`, **zero** PyTorch autograd (`loss.backward()`).
  - `tensor_parallelism_main(rank, world_size, input, config)`:
    - Exact match to `AttentionBlock(bias=False)` (`ln1`, `MultiHeadAttention` with `attn_mask=None`, residual, `ln2`, `FFN` with exact GELU, residual, `loss = out.sum()`).
    - Column-parallel `Q/K/V`, local tiled FlashAttention (Triton on CUDA, manual on CPU), Row-parallel `out_proj` + `all_reduce`; Column-parallel `fc1`, local exact GELU, Row-parallel `fc2` + `all_reduce`.
    - Manual backward overlapping `all_reduce(dX)` with `dW` matmuls.
    - Handles both `input` (accuracy test, saves `{your_name}_tp.npz` in FP32 on rank 0) and `config` (benchmarking via `get_init_params`).
  - `pipeline_parallelism_main(rank, world_size, input, config, num_micro_batches=4)`:
    - Exact match to `EightLayerMLP(n_layers=8, bias=False)` with exact GELU after every layer and `loss = out.sum() * 1e3`.
    - 1F1B schedule with async `batch_isend_irecv` P2P communication and smart micro-batch coalescing for large `num_micro_batches` (e.g., 1024 -> compute-bound GEMMs while keeping pipeline bubble <2%).
    - Gathers `out` and all 8 `linears.{i}.weight_grad` to rank 0 when `input` is provided and saves `{your_name}_pp.npz` in FP32.
- [x] `scripts/verify_and_bench_tppp.py`: Server-side accuracy checker (against `/ai/data/3-parallel-data/*.npz`) and benchmarking script.

### Phase 4: Verification & Testing
- [x] Run existing CS336 test suite (`tests/test_attention.py`, `tests/test_ddp.py`, `tests/test_sharded_optimizer.py`, `tests/test_fsdp.py`) — all CPU tests passing with zero warnings.
- [x] Add `tests/test_extras.py` (testing `DDPBucketed`, `no_sync`, tied weights, `ChunkedLinearCrossEntropy`, and end-to-end 2-process smoke runs of `scripts/train_distributed.py` for both `fsdp` and `ddp_zero1`).
- [x] Add `tests/test_tppp.py` verifying `tensor_parallelism_main` and `pipeline_parallelism_main` on `world_size=2` and `4` against reference `AttentionBlock` and `EightLayerMLP` (`rtol=1e-4, atol=1e-4` on `out` and every gradient tensor), plus AST check confirming zero `torch.nn` imports.
