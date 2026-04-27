#!/usr/bin/env bash
set -euo pipefail

GPU_ID=${GPU_ID:-0}
export CUDA_VISIBLE_DEVICES=$GPU_ID

MODEL=PatchTST
LOG_DIR="logs/astro_analy/${MODEL}"
mkdir -p "$LOG_DIR"

run_task() {
  local d_model=$1
  local e_layers=$2
  local patch_len=$3
  local stride=$4
  local lr=$5
  local bs=$6
  local tag="dm${d_model}_el${e_layers}_pl${patch_len}_s${stride}_lr${lr}_bs${bs}"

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
    --d_ff 512 \
    --dropout 0.3 \
    --e_layers "$e_layers" \
    --n_heads 16 \
    --factor 3 \
    --patch_len "$patch_len" \
    --stride "$stride" \
    --batch_size "$bs" \
    --train_epochs 10 \
    --patience 5 \
    --learning_rate "$lr" \
    --des "Astro_${MODEL}_search_${tag}" \
    --inverse \
    --itr 1 \
    > "${LOG_DIR}/${tag}.log" 2>&1
}

# Centered on the existing ETTh1Best astro configuration:
# d_model=128, e_layers=1, patch_len=16, stride=8, batch_size=32.
for d_model in 128 256; do
for e_layers in 1 2; do
for spec in "16 8" "32 16"; do
  set -- $spec
  patch_len=$1
  stride=$2
  for lr in 0.0001 0.0005; do
    run_task "$d_model" "$e_layers" "$patch_len" "$stride" "$lr" 32
  done
done; done; done

echo "=== Completed ${MODEL} astro hyperparameter search. Logs: ${LOG_DIR} ==="
