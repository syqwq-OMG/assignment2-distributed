# Assignment 3 Execution & Optimization Plan (GPU 4 & 5 — 24h Window)

## 1. Current Status & Hardware Allocation

- **Server**: `syqxzy@113.56.214.18 -p 41534 -i ~/.ssh/lmfs-2026`
- **Assigned GPUs**: **GPU 4 & GPU 5** (`CUDA_VISIBLE_DEVICES=4,5`, 2 × NVIDIA A100-SXM4-80GB, NUMA 1, NV12 NVLink)
- **Shared Environment**: `source /env/a3/bin/activate` (`torch 2.5.1+cu121`, `swanlab 0.10.6`, `tiktoken`, `triton`, `pytest`)
- **Paths**:
  - Code repo: `/home/syqxzy/assignment2-distributed` (GitHub: `syqwq-OMG/assignment2-distributed`)
  - Tokenized OWT data (`uint16`, GPT-2 BPE): `/mnt/mnt/zjdx/data/intermediate/syqxzy/owt_bin/` (`2.70B` train tokens, `65.9M` valid tokens)
  - Intermediate runs & logs (1 TB free; `/` has only 3 GB free): `/mnt/mnt/zjdx/data/intermediate/syqxzy/`

---

## 2. Completed Hyperparameter & Scaling-Law Sweep

### Phase A — `medium` (455M params, `seqlen=4096`, 4.3-min schedule-complete runs)
| Run | Optimizer | `muon_lr` | Batch (tok/step) | Decay Frac | Steps | Final Val Loss `(256×4096)` | Δ vs AdamW |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| A1 | `AdamW` | `6e-4` | 131K | 0.25 | 98 | 6.7035 | baseline |
| A2 | `NorMuon` | `2e-3` | 131K | 0.25 | 101 | 6.2811 | -0.422 |
| A3 | `NorMuon` | `4e-3` | 131K | 0.25 | 99 | 6.0931 | -0.610 |
| A4 | `NorMuon` | `8e-3` | 131K | 0.25 | 100 | 5.9295 | -0.774 |
| **A5** | **`NorMuon`** | **`4e-3`** | **65K (`grad_accum=4`)** | **0.25** | **182** | **5.4726** | **-1.231** |
| A6 | `NorMuon` | `4e-3` | 131K | 0.50 | 100 | 6.1360 | -0.568 |

### Phase B — `xl_gpt2` (1.58B) vs `2.7b` (2.67B) @ `seqlen=4096`, `65K tok/step` (6.5-min runs)
Live comparison: https://swanlab.cn/@syqwq-OMG/Assignment3-Sweep

| Run | Model | Params | Peak VRAM | Throughput | 8h Projection | Final Val Loss `(256×4096)` | SwanLab Run |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| B1 | `xl_gpt2` | 1.58B | 42.7 GB | `19.1K tok/s` | ~8.3K steps / 545M tok | 6.3123 | [4e7rv5cj](https://swanlab.cn/@syqwq-OMG/Assignment3-Sweep/runs/4e7rv5cj) |
| **B2** | **`xl_gpt2`** | **1.58B** | **42.7 GB** | **`19.1K tok/s`** | **~8.3K steps / 545M tok** | **6.2276 (Winner)** | [1nv1ocso](https://swanlab.cn/@syqwq-OMG/Assignment3-Sweep/runs/1nv1ocso) |
| B3 | `2.7b` | 2.67B | 49.9 GB | `12.1K tok/s` | ~5.3K steps / 345M tok | 6.8933 | [kycbv4te](https://swanlab.cn/@syqwq-OMG/Assignment3-Sweep/runs/kycbv4te) |

**Conclusion**: Under the 8-hour 2× A100 budget, training is strongly token-limited (`D/N < 0.4`), so `xl_gpt2` (1.58B, +58% faster than `2.7b`) + `NorMuon` (`muon_lr=6e-3`) + `65K tok/step` + `torch.compile` + `ac=half` is the clear compute-optimal configuration.

---

## 3. Stage 1 — Active Official 8-Hour DDP Run (Part 1, 15 pts)

- **Window**: `14:10 → ~22:10` (8 hours)
- **Live SwanLab Run**: https://swanlab.cn/@syqwq-OMG/Assignment3-DDP/runs/1yv64wmo
- **Config**: `xl_gpt2` (1.58B tied), `ddp_zero1`, `NorMuon (6e-3)` + fused `AdamW (1.2e-3 / 3e-3 embed)`, `cautious_wd`, `grad_clip=1.0`, `65,536 tok/step`, `ac=half`, `torch.compile`, `qk_norm`, `attn_scale`, `attn_gate`, `logit_softcap=20`, `ema_decay=0.995`, linear WSD (`decay_fraction=0.25`, `lr_min_ratio=0.067`), `eval_interval=150` (`(256, 4096)` = 1M tokens).
- **Outputs**:
  - SwanLab JSONL log: `/mnt/mnt/zjdx/data/intermediate/syqxzy/swanlog/training-1796364638443743182.jsonl`
  - Detailed training log: `/mnt/mnt/zjdx/data/intermediate/syqxzy/runs/xl_8h_final/train.log`
  - Final checkpoint: `/mnt/mnt/zjdx/data/intermediate/syqxzy/runs/xl_8h_final/checkpoints/`
- **Action**: Let this run complete uninterrupted to secure a strong baseline submission for Part 1.

---

## 4. Stage 2 — Part 2 (`TP & PP` Backward, 10 pts) Verification & Optimization

- **Window**: `~22:10 → ~22:40` (immediately after Stage 1 finishes)
- **Code Ready**: `cs336_systems/tppp.py` (8/8 CPU unit tests passing, zero `torch.nn` / `torch.nn.functional` / autograd imports, reads `os.environ["TPPP_RESULT_PATH"]`, strict IEEE FP32 `ALLOW_TF32=False` + Triton `input_precision="ieee"`).
- **Steps**:
  1. Run official evaluation harness on GPU 4 & 5:
     ```bash
     source /env/a3/bin/activate
     cd /home/syqxzy/assignment2-distributed
     CUDA_VISIBLE_DEVICES=4,5 python scripts/tppp_benchmarking.py \
       --student-file cs336_systems/tppp.py \
       --data-dir /data/3-parallel-data
     ```
  2. Verify `precision_coefficient == 1.0` for both `tp` and `pp` under `allclose(actual, expected, atol=1e-3, rtol=0.0)`.
  3. Inspect `median_seconds` and peak memory for `tp` (`B=16, T=2048, d_model=8192, d_ff=32768`) and `pp` (`B=65536, D=16384, M=1024`). Tune `PP_TARGET_MICRO_BATCH_SIZE` (e.g., `256` vs `512` vs `1024`) or Triton tile sizes if speed can be improved while maintaining `1.0` precision coefficient.
  4. Copy verified file to `/mnt/mnt/zjdx/data/hw3/syqxzy.py` and re-run `tppp_benchmarking.py --student-file /mnt/mnt/zjdx/data/hw3/syqxzy.py` to confirm the exact submitted artifact passes.

---

## 5. Stage 3 — Optional Overnight v2 8-Hour DDP Run (Part 1 Improvement)

- **Window**: `~22:45 → ~06:45` (leaves ~6 hours buffer before 24h slot ends)
- **Goal**: Beat Stage 1's last-8 validation loss average using the remaining high-leverage upgrades from `cs336-a1-sol` (implemented and CPU-tested while Stage 1 trains):
  1. **ReLU² FFN** (`--ffn relu2`): replaces 3-matrix SwiGLU with 2-matrix `relu(x W1)^2 W2` → ~15–20% higher throughput (~22–23K tok/s) and lower VRAM, potentially enabling lighter/no activation checkpointing (`ac=none` or 1/4 layers).
  2. **Multi-Table Value Embeddings (`k=5`, `--value_embeds_k 5`)**: modded-NanoGPT `.01...234` layer assignment with zero-init per-head gates (largest architecture win in `cs336-a1-sol`).
  3. **Post-Stage-1 Calibration**: Inspect Stage 1's SwanLab curve at 8 hours — check if `muon_lr=8e-3` or a different cooldown/eval interval improves the final 8-point validation average.
- **Decision Rule**: Compare Stage 1 vs Stage 3 last-8 `val/loss` average on `https://swanlab.cn/@syqwq-OMG/Assignment3-DDP` and submit the better run's SwanLab link + JSONL log.

---

## 6. Final Submission Checklist (`doc/assignment3.md`)

- [ ] **Part 1 (15 pts)**:
  - [ ] SwanLab link (`Assignment3-DDP`) showing `train/loss`, `val/loss`, `train/loss_vs_time`, `val/loss_vs_time`, `val/config_valid == 1`, `val/within_budget == 1`.
  - [ ] Last 8 validation losses average computed and recorded (`(256, 4096)` = 1,048,576 tokens).
  - [ ] Synchronized local training log (`training-*.jsonl` + `train.log`) containing wall time, `loss`, `grad_norm`, and validation `shape` + `loss`.
- [ ] **Part 2 (10 pts)**:
  - [ ] `/mnt/mnt/zjdx/data/hw3/syqxzy.py` containing `tensor_parallelism_main` and `pipeline_parallelism_main`.
  - [ ] Verified with `tppp_benchmarking.py` on 2 × A100-SXM4-80GB (`precision_coefficient == 1.0` for both TP and PP, zero forbidden `torch.nn` / `torch.nn.functional` / autograd calls).
