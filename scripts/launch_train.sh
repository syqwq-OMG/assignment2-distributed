#!/usr/bin/env bash
# Launch script for Assignment 3 Distributed LLM Training on OpenWebText
# Real assignment config (doc/assignment3.md):
#   - Hardware: 2x NVIDIA A100-SXM4-80GB (same NUMA node, e.g. GPU 0,1 over NV12)
#   - Model: xl (~1.5B: d_model=1600, L=48, H=25) or 2.7b (d_model=2560, L=32, H=32)
#   - Sequence length: 4096 | Validation: 256 x 4096 (~1M tokens), scored by avg of last 8 val losses
#   - Budget: 8 hours (SwanLab online/offline + local JSONL log)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Activate shared course environment if present and no virtualenv is active
if [[ -z "${VIRTUAL_ENV:-}" && -f /env/a3/bin/activate ]]; then
    # shellcheck disable=SC1091
    source /env/a3/bin/activate
fi

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/cs336-basics:${PYTHONPATH:-}"

GPUS="${CUDA_VISIBLE_DEVICES:-0,1}"
NPROC=$(echo "$GPUS" | awk -F',' '{print NF}')

# Recommended NCCL env settings for NV12 intra-node communication
export CUDA_VISIBLE_DEVICES="$GPUS"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}"
export OMP_NUM_THREADS=8

MODEL_SIZE="${MODEL_SIZE:-xl_gpt2}"           # xl_gpt2 (~1.5B) | xl_cs336 | 2.7b
PARALLEL_MODE="${PARALLEL_MODE:-ddp_zero1}"   # ddp_zero1 (fastest for xl on 80GB + exact NorMuon) | fsdp (for 2.7b)

if [[ -z "${DATA_DIR:-}" ]]; then
    if [[ -d "/mnt/mnt/zjdx/data/intermediate/${USER:-student}/owt_bin" ]]; then
        DATA_DIR="/mnt/mnt/zjdx/data/intermediate/${USER:-student}/owt_bin"
    else
        DATA_DIR="data/owt"
    fi
fi

if [[ -z "${OUTPUT_DIR:-}" ]]; then
    if [[ -d /mnt/mnt/zjdx/data && -w /mnt/mnt/zjdx/data ]]; then
        OUTPUT_DIR="/mnt/mnt/zjdx/data/intermediate/${USER:-student}/runs/${MODEL_SIZE}_${PARALLEL_MODE}_${NPROC}gpu"
    else
        OUTPUT_DIR="runs/${MODEL_SIZE}_${PARALLEL_MODE}_${NPROC}gpu"
    fi
fi

PROJECT_NAME="${SWANLAB_PROJECT_NAME:-Assignment3-DDP}"
RUN_NAME="${SWANLAB_RUN_NAME:-${MODEL_SIZE}-${PARALLEL_MODE}-normuon-${NPROC}gpu}"
unset SWANLAB_PROJECT

if command -v torchrun >/dev/null 2>&1; then
    TORCHRUN_CMD=(torchrun)
else
    TORCHRUN_CMD=(uv run torchrun)
fi

# Sweep-validated optimal config for 2 x A100-80GB, xl_gpt2 (1.58B), seqlen=4096, 8h budget (~8,300 steps / ~545M tok):
#   - Phase A + B winners: NorMuon (muon_lr=6e-3, adam=1.2e-3, embed=3e-3), 65K tok/step (grad_accum=4),
#     linear WSD decay_fraction=0.25, ac=half, --compile (~19.1K tok/s, 42.7GB/80GB VRAM), ema_decay=0.995
#   - eval_interval=150 (~55 evals over 8h -> last 8 evals land cleanly in the final 1h cooldown tail)
"${TORCHRUN_CMD[@]}" --standalone --nproc_per_node="$NPROC" "${REPO_ROOT}/scripts/train_distributed.py" \
    --data_dir "$DATA_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --model_size "$MODEL_SIZE" \
    --context_length 4096 \
    --valid_seqs 256 \
    --parallel_mode "$PARALLEL_MODE" \
    --dtype bf16 \
    --attn_backend sdpa \
    --use_chunked_ce \
    --ce_chunk_size 4096 \
    --logit_softcap 20.0 \
    --qk_norm \
    --attn_scale \
    --attn_gate \
    --tie_embeddings \
    --activation_checkpointing half \
    --compile \
    --prefetch \
    --data_sampling shuffled \
    --optimizer normuon \
    --muon_lr 6e-3 \
    --learning_rate 1.2e-3 \
    --embed_lr 3.0e-3 \
    --cautious_wd \
    --muon_momentum_warmup 300 \
    --grad_clip 1.0 \
    --micro_batch_size 2 \
    --grad_accum_steps 4 \
    --lr_schedule wsd_time \
    --wsd_decay_shape linear \
    --decay_fraction 0.25 \
    --lr_min_ratio 0.067 \
    --warmup_iters 150 \
    --max_time_hours 8.0 \
    --ema \
    --ema_decay 0.995 \
    --eval_interval 150 \
    --eval_time_minutes 0 \
    --log_interval 10 \
    --use_swanlab \
    --swanlab_project "$PROJECT_NAME" \
    --swanlab_run_name "$RUN_NAME" \
    "$@"
