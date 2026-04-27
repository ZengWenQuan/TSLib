#!/bin/bash
# ChronoMixer 容量搜索脚本：针对长序列退化问题
# 目标：通过调整 d_model (和 dropout) 来验证是否能解决长序列 (seq_len=720) 下的性能退化
# 数据集: Weather, 预测长度: 96

export CUDA_VISIBLE_DEVICES=0

model_name=MSTFN_Ablation_GlobalAttn_NoPool  # ChronoMixer

# ====== 固定参数 ======
root_path="./dataset/weather/"
data_path="weather.csv"
data="custom"
enc_in=21
c_out=21
pred_len=96
patch_len=8      # 保持与主实验一致
num_layers=3     # 保持与主实验一致
batch_size=4     # 显存允许的话可以调大，但为了公平保持一致
learning_rate=0.001

# ====== 搜索网格 ======
# 重点关注退化点 720 和 参照点 336
seq_lens="192 336 512 720"
# 尝试更大的 d_model，以及配套的 dropout
# 格式: "d_model,dropout"
grid_params=(
    "64,0.1"   # Baseline (当前配置)
    "128,0.1"  # 加大容量
    "128,0.2"  # 加大容量 + 正则化 (防止过拟合)
    "256,0.1"  # 更大容量
    "256,0.2"  # 更大容量 + 正则化
)

LOG_DIR="./logs/tuning/seq_len_capacity"
mkdir -p $LOG_DIR

echo "=== ChronoMixer Capacity Search: seq_len vs d_model ==="
echo "Logs will be saved to: $LOG_DIR"

for param in "${grid_params[@]}"; do
    IFS=',' read -r d_model dropout <<< "$param"
    
    pids=()
    for seq_len in $seq_lens; do
        # 定义日志文件，包含参数信息
        log_name="Chrono_seq${seq_len}_dm${d_model}_drop${dropout}.log"
        log_file="${LOG_DIR}/${log_name}"
        
        # 检查是否已运行
        if [ -f "$log_file" ] && grep -q "mse:" "$log_file"; then
            echo "[SKIP] $log_name already exists."
            continue
        fi
        
        echo ">> Bkg Run seq_len=${seq_len} | d_model=${d_model} | dropout=${dropout} ..."
        
        python -u run.py \
          --task_name long_term_forecast \
          --is_training 1 \
          --root_path $root_path \
          --data_path $data_path \
          --model_id "weather_seq${seq_len}_dm${d_model}_search" \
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
          --des 'Capacity_Search' \
          --itr 1 \
          > "$log_file" 2>&1 &
        
        pids+=($!)
    done
    
    # Wait for this batch of seq_lens to finish
    if [ ${#pids[@]} -gt 0 ]; then
        echo "Waiting for PIDs: ${pids[@]}..."
        wait "${pids[@]}"
    fi
done

echo "=== Search Completed ==="
echo "Check results in $LOG_DIR"
