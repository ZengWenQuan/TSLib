#!/usr/bin/env bash
set -euo pipefail

GPU_ID=${GPU_ID:-0}
export CUDA_VISIBLE_DEVICES=$GPU_ID

MODEL=TimeKAN
LOG_DIR="logs/astro_analy/${MODEL}"
mkdir -p "$LOG_DIR"

run_task() {
  local d_model=$1
  local e_layers=$2
  local down_layers=$3
  local begin_order=$4
  local lr=$5
  local bs=$6
  local tag="dm${d_model}_el${e_layers}_down${down_layers}_bo${begin_order}_lr${lr}_bs${bs}"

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
    --label_len 0 \
    --pred_len 4 \
    --enc_in 1 \
    --c_out 1 \
    --d_model "$d_model" \
    --d_ff 32 \
    --e_layers "$e_layers" \
    --down_sampling_layers "$down_layers" \
    --down_sampling_window 2 \
    --begin_order "$begin_order" \
    --dropout 0.1 \
    --batch_size "$bs" \
    --train_epochs 10 \
    --patience 5 \
    --learning_rate "$lr" \
    --des "Astro_${MODEL}_search_${tag}" \
    --inverse \
    --itr 1 \
    > "${LOG_DIR}/${tag}.log" 2>&1
}

# Centered on official ETTh1 TimeKAN settings:
# d_model=16, d_ff=32, e_layers=2, down_sampling_window=2,
# down_sampling_layers in {1,2,3}, begin_order in {0,1}, lr=0.01.
for d_model in 16 32; do
for down_layers in 1 2 3; do
for begin_order in 0 1; do
for lr in 0.005 0.01; do
  run_task "$d_model" 2 "$down_layers" "$begin_order" "$lr" 8
done; done; done; done

echo "=== Completed ${MODEL} astro hyperparameter search. Logs: ${LOG_DIR} ==="
