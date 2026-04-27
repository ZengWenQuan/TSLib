#!/bin/bash
# Reproduction script for weather dataset with optimal hyperparameters
# Optimal hyperparameters: d_model=64, num_layers=3, patch_len=8, learning_rate=0.001, batch_size=4

export CUDA_VISIBLE_DEVICES=0

model_name=MSTFN_Ablation_GlobalAttn_NoPool
dataset="weather"
pred_len=96

# Optimal hyperparameters
dm=64
nl=3
pl=8
lr=0.001
bs=4
dropout=0.1

# Dataset configuration
root_path="./dataset/weather/"
data_path="weather.csv"
data="custom"
enc_in=21
c_out=21

# Create log directory
BASE_LOG_DIR="./logs/${model_name}/reproduce"
mkdir -p $BASE_LOG_DIR
log_file="${BASE_LOG_DIR}/weather_${pred_len}_dm${dm}_nl${nl}_pl${pl}_lr${lr}_bs${bs}.log"

echo "=== Reproduction Script for ${model_name} on ${dataset} ==="
echo "Optimal Hyperparameters:"
echo "  d_model: $dm"
echo "  num_layers: $nl"
echo "  patch_len: $pl"
echo "  learning_rate: $lr"
echo "  batch_size: $bs"
echo "  pred_len: $pred_len"
echo "Log file: $log_file"
echo ""

# Run training and testing
python -u run.py \
  --task_name long_term_forecast --is_training 1 \
  --root_path $root_path --data_path $data_path \
  --model_id "${dataset}_96_${pred_len}_${model_name}_dm${dm}_nl${nl}_pl${pl}_lr${lr}_bs${bs}" \
  --model $model_name --data $data --features M \
  --seq_len 96 --label_len 48 --pred_len $pred_len \
  --enc_in $enc_in --dec_in $enc_in --c_out $c_out \
  --d_model $dm --num_layers $nl --patch_len $pl \
  --dropout $dropout \
  --learning_rate $lr --batch_size $bs \
  --des 'Reproduce_Optimal' --itr 1 \
  > "$log_file" 2>&1

echo ""
echo "=== Reproduction Completed ==="
echo "Results saved to: $log_file"
echo "Model checkpoint saved to: ./checkpoints/"
echo "Test results saved to: ./test_results/"
