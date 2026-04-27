#!/bin/bash
# 复现 ETTh1 上 MSTFN_Ablation_GlobalAttn_NoPool 在 pred_len=96 下的最优配置：
# dm64_nl3_pl32_lr0.001_bs8

export CUDA_VISIBLE_DEVICES=0

model_name=MSTFN_Ablation_GlobalAttn_NoPool
dataset="ETTh1"
pred_len=96

# 其余超参数与 ETTh1_search.sh 保持一致
dm=64
nl=3
pl=32
lr=0.001
bs=8
dropout=0.1

BASE_LOG_DIR="./logs/${model_name}/best"
dataset_log_dir="${BASE_LOG_DIR}/${dataset}_${pred_len}"
mkdir -p "$dataset_log_dir"

log_file="${dataset_log_dir}/dm${dm}_nl${nl}_pl${pl}_lr${lr}_bs${bs}.log"

root_path="./dataset/ETT-small/"
data_path="ETTh1.csv"
data="ETTh1"
enc_in=7
c_out=7

echo "=== Run Best Config for ${model_name} on ${dataset}, pred_len=${pred_len} ==="
echo "DM=${dm} NL=${nl} PL=${pl} LR=${lr} BS=${bs}"
echo "Log file: $log_file"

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
  --des 'HyperSearch_GlobalAttn' --itr 1 \
  > "$log_file" 2>&1

echo "=== Best Config Run Completed ==="

