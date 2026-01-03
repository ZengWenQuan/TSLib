#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

# Base log directory
BASE_LOG_DIR="./logs/ablation"
mkdir -p $BASE_LOG_DIR

# --- Ablation: ChannelMix ---
model_name="MSTFN_Ablation_ChannelMix"
log_dir="${BASE_LOG_DIR}/${model_name}"
mkdir -p $log_dir
echo "=== Ablation: ${model_name} ==="

for pred_len in 96 192 336 720; do
  case $pred_len in
    96)  d_model=512; nl=2; pl=32; do=0.1;  bs=4 ;;
    192) d_model=256; nl=2; pl=24; do=0.1;  bs=4 ;;
    336) d_model=512; nl=4; pl=24; do=0.15; bs=4 ;;
    720) d_model=256; nl=4; pl=32; do=0.1;  bs=4 ;;
  esac
  
  echo "Running pred_len=${pred_len}..."
  python -u run.py \
    --task_name long_term_forecast --is_training 1 \
    --root_path ./dataset/ETT-small/ --data_path ETTh1.csv \
    --model_id ETTh1_96_${pred_len}_Ablation_ChannelMix \
    --model $model_name --data ETTh1 --features M \
    --seq_len 96 --label_len 48 --pred_len $pred_len \
    --d_model $d_model --num_layers $nl --patch_len $pl --dropout $do --batch_size $bs \
    --des 'Ablation_ChannelMix' --itr 1 \
    > "${log_dir}/pred${pred_len}.log" 2>&1
done

echo "ChannelMix ablation experiment completed."
