#!/bin/bash
# 消融实验训练脚本 - Weather 数据集
# 每个预测长度使用对应的最优超参数

export CUDA_VISIBLE_DEVICES=0

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT_DIR" || exit 1

# 日志目录
log_dir="$ROOT_DIR/logs/attn_ablation"
mkdir -p $log_dir

# 公共参数
data_path="weather.csv"
data="custom"
root_path="$ROOT_DIR/dataset/weather/"
seq_len=96
label_len=48
train_epochs=10
patience=3

echo "============================================"
echo "消融实验 - Weather 数据集"
echo "日志输出目录: $log_dir"
echo "============================================"

# 定义每个预测长度对应的超参数
# pred_len: d_model, num_layers, patch_len, lr, batch_size
# 96:  64, 3, 8, 0.001, 4
# 192: 64, 3, 8, 0.001, 4
# 336: 32, 3, 8, 0.001, 4
# 720: 64, 3, 8, 0.001, 8

# 检查日志是否已完成（包含mse和mae指标）
check_completed() {
    local log_file=$1
    if [ -f "$log_file" ]; then
        if grep -q "mse" "$log_file" && grep -q "mae" "$log_file"; then
            return 0  # 已完成
        fi
    fi
    return 1  # 未完成
}

run_ablation() {
    local model_name=$1
    local ablation_tag=$2
    
    echo ">>> 开始训练: $ablation_tag"
    
    # # pred_len=96: d_model=64, num_layers=3, patch_len=8, lr=0.001, bs=4
    # log_file="${log_dir}/Weather_${ablation_tag}_96.log"
    # if check_completed "$log_file"; then
    #     echo "  预测长度: 96 -> 已完成，跳过"
    # else
    #     echo "  预测长度: 96 -> $log_file"
    #     python -u run.py \
    #         --task_name long_term_forecast \
    #         --is_training 1 \
    #         --root_path $root_path \
    #         --data_path $data_path \
    #         --model_id Weather_${seq_len}_96_ablation_${ablation_tag} \
    #         --model $model_name \
    #         --data $data \
    #         --features M \
    #         --seq_len $seq_len \
    #         --label_len $label_len \
    #         --pred_len 96 \
    #         --enc_in 21 \
    #         --dec_in 21 \
    #         --c_out 21 \
    #         --d_model 64 \
    #         --num_layers 3 \
    #         --patch_len 8 \
    #         --learning_rate 0.001 \
    #         --batch_size 4 \
    #         --train_epochs $train_epochs \
    #         --patience $patience \
    #         --des "Ablation_${ablation_tag}" > $log_file 2>&1
    # fi

    # # pred_len=192: d_model=64, num_layers=3, patch_len=8, lr=0.001, bs=4
    # log_file="${log_dir}/Weather_${ablation_tag}_192.log"
    # if check_completed "$log_file"; then
    #     echo "  预测长度: 192 -> 已完成，跳过"
    # else
    #     echo "  预测长度: 192 -> $log_file"
    #     python -u run.py \
    #         --task_name long_term_forecast \
    #         --is_training 1 \
    #         --root_path $root_path \
    #         --data_path $data_path \
    #         --model_id Weather_${seq_len}_192_ablation_${ablation_tag} \
    #         --model $model_name \
    #         --data $data \
    #         --features M \
    #         --seq_len $seq_len \
    #         --label_len $label_len \
    #         --pred_len 192 \
    #         --enc_in 21 \
    #         --dec_in 21 \
    #         --c_out 21 \
    #         --d_model 64 \
    #         --num_layers 3 \
    #         --patch_len 8 \
    #         --learning_rate 0.001 \
    #         --batch_size 4 \
    #         --train_epochs $train_epochs \
    #         --patience $patience \
    #         --des "Ablation_${ablation_tag}" > $log_file 2>&1
    # fi

    # pred_len=336: d_model=32, num_layers=3, patch_len=8, lr=0.001, bs=4
    log_file="${log_dir}/Weather_${ablation_tag}_336.log"
    if check_completed "$log_file"; then
        echo "  预测长度: 336 -> 已完成，跳过"
    else
        echo "  预测长度: 336 -> $log_file"
        python -u "$ROOT_DIR/run.py" \
            --task_name long_term_forecast \
            --is_training 1 \
            --root_path $root_path \
            --data_path $data_path \
            --model_id Weather_${seq_len}_336_ablation_${ablation_tag} \
            --model $model_name \
            --data $data \
            --features M \
            --seq_len $seq_len \
            --label_len $label_len \
            --pred_len 336 \
            --enc_in 21 \
            --dec_in 21 \
            --c_out 21 \
            --d_model 32 \
            --num_layers 3 \
            --patch_len 8 \
            --learning_rate 0.001 \
            --batch_size 4 \
            --train_epochs $train_epochs \
            --patience $patience \
            --des "Ablation_${ablation_tag}" > $log_file 2>&1
    fi

    # # pred_len=720: d_model=64, num_layers=3, patch_len=8, lr=0.001, bs=8
    # log_file="${log_dir}/Weather_${ablation_tag}_720.log"
    # if check_completed "$log_file"; then
    #     echo "  预测长度: 720 -> 已完成，跳过"
    # else
    #     echo "  预测长度: 720 -> $log_file"
    #     python -u run.py \
    #         --task_name long_term_forecast \
    #         --is_training 1 \
    #         --root_path $root_path \
    #         --data_path $data_path \
    #         --model_id Weather_${seq_len}_720_ablation_${ablation_tag} \
    #         --model $model_name \
    #         --data $data \
    #         --features M \
    #         --seq_len $seq_len \
    #         --label_len $label_len \
    #         --pred_len 720 \
    #         --enc_in 21 \
    #         --dec_in 21 \
    #         --c_out 21 \
    #         --d_model 64 \
    #         --num_layers 3 \
    #         --patch_len 8 \
    #         --learning_rate 0.001 \
    #         --batch_size 8 \
    #         --train_epochs $train_epochs \
    #         --patience $patience \
    #         --des "Ablation_${ablation_tag}" > $log_file 2>&1
    # fi
}

# 1. w/o Global (移除全局分支)
run_ablation "MSTFN_Ablation_NoGlobal" "NoGlobal"

# 2. w/o Local (移除局部分支)
run_ablation "MSTFN_Ablation_NoLocal" "NoLocal"

# 3. w/o Gating (移除门控机制)
run_ablation "MSTFN_Ablation_NoGate" "NoGate"

# 4. w/ ChannelMix (加入通道混合)
run_ablation "MSTFN_Ablation_ChannelMix" "ChannelMix"

echo "============================================"
echo "Weather 消融实验完成!"
echo "日志文件保存在: $log_dir"
echo "============================================"
