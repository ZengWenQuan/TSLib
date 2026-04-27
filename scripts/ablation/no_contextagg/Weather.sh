#!/bin/bash

export CUDA_VISIBLE_DEVICES=0

ROOT_DIR="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT_DIR" || exit 1

data_path="weather.csv"
data="custom"
root_path="$ROOT_DIR/dataset/weather/"
seq_len=96
label_len=48
train_epochs=10
patience=3
ablation_tag="NoContextAgg"
model_name="MSTFN_Ablation_NoContextAgg"
dataset_name="Weather"
log_dir="$ROOT_DIR/logs/ablation_add/$model_name/$dataset_name"
mkdir -p "$log_dir"

check_completed() {
    local log_file=$1
    [ -f "$log_file" ] && grep -Eq 'mse:[^,]+, mae:[^[:space:]]+' "$log_file"
}

run_case() {
    local pred_len=$1
    local d_model=$2
    local num_layers=$3
    local patch_len=$4
    local lr=$5
    local batch_size=$6
    local log_file="${log_dir}/${pred_len}.log"

    if check_completed "$log_file"; then
        echo "Weather ${ablation_tag} ${pred_len}: done, skip"
        return
    fi

    python -u "$ROOT_DIR/run.py" \
        --task_name long_term_forecast --is_training 1 \
        --root_path "$root_path" --data_path "$data_path" \
        --model_id "Weather_${seq_len}_${pred_len}_ablation_${ablation_tag}" \
        --model "$model_name" --data "$data" --features M \
        --seq_len "$seq_len" --label_len "$label_len" --pred_len "$pred_len" \
        --enc_in 21 --dec_in 21 --c_out 21 \
        --d_model "$d_model" --num_layers "$num_layers" --patch_len "$patch_len" \
        --learning_rate "$lr" --batch_size "$batch_size" \
        --train_epochs "$train_epochs" --patience "$patience" \
        --des "Ablation_${ablation_tag}" > "$log_file" 2>&1
}

run_case 96 64 3 8 0.001 4
run_case 192 64 3 8 0.001 4
run_case 336 32 3 8 0.001 4
run_case 720 64 3 8 0.001 8
