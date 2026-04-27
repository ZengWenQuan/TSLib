#!/usr/bin/env bash
set -euo pipefail

GPU_ID=${GPU_ID:-0}
export CUDA_VISIBLE_DEVICES=$GPU_ID

MODEL=ChronoMixer
LOG_DIR="logs/astro_analy/${MODEL}"
mkdir -p "$LOG_DIR"

run_task() {
  local d_model=$1
  local e_layers=$2
  local patch_len=$3
  local lr=$4
  local bs=$5
  local tag="dm${d_model}_el${e_layers}_pl${patch_len}_lr${lr}_bs${bs}"

  echo ">>> ${MODEL} ${tag}"
  python -u run.py \
    --task_name external_regression \
    --is_training 1 \
    --root_path ./dataset/specData/ \
    --model_id specData_${MODEL}_${tag} \
    --model $MODEL \
    --data specdata \
    --features S \
    --seq_len 5000 \
    --pred_len 4 \
    --enc_in 1 \
    --c_out 1 \
    --d_model "$d_model" \
    --d_ff 256 \
    --n_heads 4 \
    --e_layers "$e_layers" \
    --patch_len "$patch_len" \
    --dropout 0.1 \
    --batch_size "$bs" \
    --train_epochs 10 \
    --patience 5 \
    --learning_rate "$lr" \
    --itr 1 \
    --inverse \
    --des "Astro_${MODEL}_search_${tag}" \
    > "${LOG_DIR}/${tag}.log" 2>&1
}

# Centered on the existing ETTh1Best astro configuration:
# d_model=64, e_layers=3, patch_len=32, lr=1e-4, batch_size=8.
for d_model in 64 128; do
for e_layers in 2 3; do
for patch_len in 32 64; do
for lr in 0.0001 0.0005; do
  run_task "$d_model" "$e_layers" "$patch_len" "$lr" 8
done; done; done; done

echo "=== Completed ${MODEL} astro hyperparameter search. Logs: ${LOG_DIR} ==="
