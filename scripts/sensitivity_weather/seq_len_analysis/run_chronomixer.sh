#!/bin/bash
# ChronoMixer 超参数敏感性分析：回望长度 (seq_len)
# 数据集: Weather, 预测长度: 96

export CUDA_VISIBLE_DEVICES=0

model_name=MSTFN_Ablation_GlobalAttn_NoPool  # ChronoMixer

# ====== 最优超参数配置 ======
d_model=64
num_layers=3
patch_len=8
learning_rate=0.001
batch_size=4
dropout=0.1

# ====== 数据集配置 ======
root_path="./dataset/weather/"
data_path="weather.csv"
data="custom"
enc_in=21
c_out=21
pred_len=96

# ====== 待分析的回望长度 ======
seq_lens="96 192 336 512 720"

LOG_DIR="./logs/sensitivity/seq_len"
mkdir -p $LOG_DIR

echo "=== ChronoMixer Sensitivity Analysis: seq_len on Weather (pred_len=96) ==="

for seq_len in $seq_lens; do
    log_file="${LOG_DIR}/ChronoMixer_seq${seq_len}_pred${pred_len}.log"
    
    if [ -f "$log_file" ] && grep -q "mse:" "$log_file" && grep -q "mae:" "$log_file"; then
        echo "[SKIP] seq_len=${seq_len} already completed."
        continue
    fi
    
    echo ">> Running seq_len=${seq_len}..."
    
    python -u run.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path $root_path \
      --data_path $data_path \
      --model_id "weather_${seq_len}_${pred_len}_ChronoMixer_sensitivity" \
      --model $model_name \
      --data $data \
      --features M \
      --seq_len $seq_len \
      --label_len $((seq_len / 2)) \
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
      --des 'Sensitivity_SeqLen' \
      --itr 1 \
      > "$log_file" 2>&1
    
    echo "[DONE] seq_len=${seq_len}"
done

echo "=== ChronoMixer Sensitivity (seq_len) Completed ==="
