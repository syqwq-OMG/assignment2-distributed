#!/usr/bin/env bash
# Launch script for Assignment 3 Distributed LLM Training on OpenWebText
# Hardware topology (doc/topo-table.md): 8x GPU NV12 full-mesh, GPU 0-3 on NUMA 0, GPU 4-7 on NUMA 1.
# Default: 2 GPUs on same NUMA node (GPU 0,1) over NV12 NVLink.
set -euo pipefail

GPUS="${CUDA_VISIBLE_DEVICES:-0,1}"
NPROC=$(echo "$GPUS" | awk -F',' '{print NF}')

# Recommended NCCL env settings for NV12 intra-node communication
export CUDA_VISIBLE_DEVICES="$GPUS"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS=8

DATA_DIR="${DATA_DIR:-data/owt}"
MODEL_SIZE="${MODEL_SIZE:-xl_gpt2}"         # xl_gpt2 | xl_cs336 | 2.7b
PARALLEL_MODE="${PARALLEL_MODE:-fsdp}"      # fsdp | ddp_zero1 | ddp_bucketed
OUTPUT_DIR="${OUTPUT_DIR:-runs/${MODEL_SIZE}_${PARALLEL_MODE}_${NPROC}gpu}"

# For 2 GPUs with seqlen=4096:
#   micro_batch_size=2, grad_accum_steps=16, world_size=2 -> global_bs=64 -> 262,144 tokens/step
#   Tune micro_batch_size up (e.g. 4) and activation_checkpointing=half/none if VRAM allows (e.g. 80GB GPUs).
uv run torchrun --standalone --nproc_per_node="$NPROC" scripts/train_distributed.py \
    --data_dir "$DATA_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --model_size "$MODEL_SIZE" \
    --context_length 4096 \
    --num_valid_seqs 256 \
    --parallel_mode "$PARALLEL_MODE" \
    --dtype bf16 \
    --attn_backend sdpa \
    --use_chunked_ce \
    --ce_chunk_size 1024 \
    --activation_checkpointing block \
    --micro_batch_size 2 \
    --grad_accum_steps 16 \
    --learning_rate 3e-4 \
    --min_learning_rate 3e-5 \
    --lr_schedule wsd_time \
    --decay_fraction 0.15 \
    --warmup_iters 150 \
    --max_time_hours 8.0 \
    --eval_interval 50 \
    --eval_time_minutes 20 \
    --log_interval 5 \
    --use_wandb \
    --wandb_project cs336-assignment3-owt \
    --wandb_run_name "${MODEL_SIZE}-${PARALLEL_MODE}-${NPROC}gpu" \
    "$@"
