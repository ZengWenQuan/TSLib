#!/bin/bash
# ChronoMixer 超参数敏感性分析：Patch长度 (patch_len)
# 数据集: Weather, 预测长度: 96

export CUDA_VISIBLE_DEVICES=0

model_name=MSTFN_Ablation_GlobalAttn_NoPool  # ChronoMixer

# ====== 最优超参数配置 ======
d_model=64
num_layers=3
learning_rate=0.001
batch_size=4
dropout=0.1

# ====== 数据集配置 ======
root_path="./dataset/weather/"
data_path="weather.csv"
data="custom"
enc_in=21
c_out=21
seq_len=96
pred_len=96

# ====== 待分析的Patch长度 ======
patch_lens="4 8 12 16 24 32"

LOG_DIR="./logs/sensitivity/patch_len"
mkdir -p $LOG_DIR

echo "=== ChronoMixer Sensitivity Analysis: patch_len on Weather (pred_len=96) ==="

for patch_len in $patch_lens; do
    log_file="${LOG_DIR}/ChronoMixer_pl${patch_len}_pred${pred_len}.log"
    
    if [ -f "$log_file" ] && grep -q "mse:" "$log_file" && grep -q "mae:" "$log_file"; then
        echo "[SKIP] patch_len=${patch_len} already completed."
        continue
    fi
    
    echo ">> Running patch_len=${patch_len}..."
    
    python -u run.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path $root_path \
      --data_path $data_path \
      --model_id "weather_${seq_len}_${pred_len}_ChronoMixer_pl${patch_len}" \
      --model $model_name \
      --data $data \
      --features M \
      --seq_len $seq_len \
      --label_len 48 \
      --pred_len $pred_len \
      --enc_in $enc_in \
      --dec_in $enc_in \
      --c_out $c_out \
      --d_model $d_model \
      --num_layers $num_layers \
      --patch_len $patch_len \
      --dropout $dropout \
      --learning_rate $learning_rate \
      --batch_size $batch_size \
      --des 'Sensitivity_PatchLen' \
      --itr 1 \
      > "$log_file" 2>&1
    
    echo "[DONE] patch_len=${patch_len}"
done

echo "=== ChronoMixer Sensitivity (patch_len) Completed ==="
