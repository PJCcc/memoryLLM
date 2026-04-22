#!/bin/bash

# Training Configuration
# Set PRIORITY_LOCAL=True to prioritize locally cached/downloaded resources
export PRIORITY_LOCAL=True
# Use gitee to speed up downloads in China
export HF_ENDPOINT=https://hf-mirror.com
# export HF_HOME=~/.cache/gitee-ai

# Dataset Configuration
# Biomedical dataset path
DATA_PATH="/app/memoryLLM/dataset/data/*.parquet"
DATA_CONFIG="default"

MODEL="/app/weights/Qwen3-4B"
# Use the checkpoint as the starting model to apply new LR

DS_CONFIG_PATH="ds_config_zero3.json"
USE_LORA=False
Q_LORA=False
OUTPUT_DIR="checkpoints"
ENGRAM_WARMUP_STEPS=0
ENGRAM_SOFT_CONSTRAINT_STEPS=0
ENGRAM_VOCAB_SIZE="20000 2000"
ENGRAM_LAYER_IDS="0 1 3 5 7 9 11 13"
VISIBLE_GPUS=0,1,2,3
TRAINING_PROFILE="${TRAINING_PROFILE:-conservative}"  # conservative | speed

# Profile presets for memory/speed trade-off.
if [ "$TRAINING_PROFILE" = "conservative" ]; then
    MODEL_MAX_LENGTH=2048
    PER_DEVICE_TRAIN_BATCH_SIZE=1
    PER_DEVICE_EVAL_BATCH_SIZE=1
    GRADIENT_ACCUMULATION_STEPS=8
    SAVE_STEPS=1000
    EVAL_STEPS=2000
    GRADIENT_CHECKPOINTING_FLAG="--gradient_checkpointing"
elif [ "$TRAINING_PROFILE" = "speed" ]; then
    MODEL_MAX_LENGTH=4096
    PER_DEVICE_TRAIN_BATCH_SIZE=2
    PER_DEVICE_EVAL_BATCH_SIZE=1
    GRADIENT_ACCUMULATION_STEPS=4
    SAVE_STEPS=1000
    EVAL_STEPS=1000
    GRADIENT_CHECKPOINTING_FLAG=""
else
    echo "Invalid TRAINING_PROFILE: $TRAINING_PROFILE (expected: conservative or speed)"
    exit 1
fi


# Checkpoint to resume from
# Leave empty to start a new training run (Set empty to force new LR)
RESUME_PATH=""
MASTER_PORT=$(shuf -n 1 -i 29500-65535)

# Disable pathname expansion so '*.parquet' is passed literally to Python arg parser.
set -f

echo "TRAINING_PROFILE=${TRAINING_PROFILE}"
echo "MODEL_MAX_LENGTH=${MODEL_MAX_LENGTH}, TRAIN_BS=${PER_DEVICE_TRAIN_BATCH_SIZE}, EVAL_BS=${PER_DEVICE_EVAL_BATCH_SIZE}, GA=${GRADIENT_ACCUMULATION_STEPS}"

set -- deepspeed --master_port "${MASTER_PORT}" train_engram_qwen.py \
    --model_name_or_path "$MODEL" \
    --data_path "$DATA_PATH" \
    --data_config "$DATA_CONFIG" \
    --eval_data_path "$DATA_PATH" \
    --bf16 True \
    --output_dir "$OUTPUT_DIR" \
    --num_train_epochs 1 \
    --save_strategy "steps" \
    --save_steps "${SAVE_STEPS}" \
    --eval_strategy "steps" \
    --eval_steps "${EVAL_STEPS}" \
    --prediction_loss_only True \
    --learning_rate 1e-5 \
    --weight_decay 0.005 \
    --adam_beta2 0.95 \
    --do_train \
    --warmup_ratio 0.005 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --report_to "tensorboard" \
    --remove_unused_columns False \
    --use_lora "${USE_LORA}" \
    --q_lora "${Q_LORA}" \
    --engram_warmup_steps "${ENGRAM_WARMUP_STEPS}" \
    --engram_soft_constraint_steps "${ENGRAM_SOFT_CONSTRAINT_STEPS}" \
    --engram_vocab_size ${ENGRAM_VOCAB_SIZE} \
    --engram_layer_ids ${ENGRAM_LAYER_IDS} \
    --dataloader_num_workers 0 \
    --dataloader_pin_memory False \
    --deepspeed "${DS_CONFIG_PATH}" \
    --model_max_length "${MODEL_MAX_LENGTH}" \
    --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE}" \
    --per_device_eval_batch_size "${PER_DEVICE_EVAL_BATCH_SIZE}" \
    --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}" \
    --group_by_length True

if [ -n "$GRADIENT_CHECKPOINTING_FLAG" ]; then
    set -- "$@" "$GRADIENT_CHECKPOINTING_FLAG"
fi

if [ -n "$RESUME_PATH" ]; then
    set -- "$@" --resume_path "$RESUME_PATH"
fi

CUDA_VISIBLE_DEVICES=$VISIBLE_GPUS "$@"
