#!/usr/bin/env bash
# Launch Qwen3-VL-8B LoRA SFT (M0 baseline) with 4-GPU DDP.
#
# Usage:
#   bash run_sft.sh
#
# Notes:
#   - LoRA + 8B fits comfortably in 96GB cards, so no DeepSpeed/ZeRO needed.
#   - If you OOM, lower MAX_PIXELS or PER_DEVICE_BATCH in train_qwen3vl_sft.py.
#   - Override MODEL_PATH / DATA_PATH / OUTPUT_DIR via environment variables.
set -e

export CUDA_VISIBLE_DEVICES=0,1,2,3
export TOKENIZERS_PARALLELISM=false
# fragmentation guard for long multimodal sequences
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

NUM_GPUS=4

torchrun --nproc_per_node=${NUM_GPUS} --master_port=29501 \
    train_qwen3vl_sft.py

echo "[run_sft] training finished."
