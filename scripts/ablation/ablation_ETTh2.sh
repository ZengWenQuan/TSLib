#!/bin/bash
# 消融实验训练脚本 - ETTh2 数据集
# 并行优化版：同一个 Ablation Tag 下的 4 个 Horizon 并行运行

export CUDA_VISIBLE_DEVICES=0

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT_DIR" || exit 1

log_dir="$ROOT_DIR/logs/attn_ablation"
mkdir -p $log_dir

data_path="ETTh2.csv"
data="ETTh2"
root_path="$ROOT_DIR/dataset/ETT-small/"
seq_len=96
label_len=48
train_epochs=10
patience=3

echo "============================================"
echo "消融实验 - ETTh2 数据集 (并发版)"
echo "日志输出目录: $log_dir"
echo "============================================"

run_ablation() {
    local model_name=$1
    local ablation_tag=$2
    
    echo ">>> 开始组训练: $ablation_tag (4 并行)"
    
    # 1. Pred Len 96
    log_file="${log_dir}/ETTh2_${ablation_tag}_96.log"
    if [ -f "$log_file" ] && tail -n 10 "$log_file" | grep -qi "mse" && tail -n 10 "$log_file" | grep -qi "mae"; then
        echo "  [96] 任务已完成，跳过..."
    else
        echo "  [96] 启动训练 -> $log_file"
        python -u "$ROOT_DIR/run.py" \
            --task_name long_term_forecast --is_training 1 \
            --root_path $root_path --data_path $data_path --model_id ETTh2_${seq_len}_96_ablation_${ablation_tag} \
            --model $model_name --data $data --features M \
            --seq_len $seq_len --label_len $label_len --pred_len 96 \
            --enc_in 7 --dec_in 7 --c_out 7 \
            --d_model 128 --num_layers 2 --patch_len 32 --learning_rate 0.0001 --batch_size 4 \
            --train_epochs $train_epochs --patience $patience \
            --des "Ablation_${ablation_tag}" > $log_file 2>&1 &
    fi

    # 2. Pred Len 192
    log_file="${log_dir}/ETTh2_${ablation_tag}_192.log"
    if [ -f "$log_file" ] && tail -n 10 "$log_file" | grep -qi "mse" && tail -n 10 "$log_file" | grep -qi "mae"; then
        echo "  [192] 任务已完成，跳过..."
    else
        echo "  [192] 启动训练 -> $log_file"
        python -u "$ROOT_DIR/run.py" \
            --task_name long_term_forecast --is_training 1 \
            --root_path $root_path --data_path $data_path --model_id ETTh2_${seq_len}_192_ablation_${ablation_tag} \
            --model $model_name --data $data --features M \
            --seq_len $seq_len --label_len $label_len --pred_len 192 \
            --enc_in 7 --dec_in 7 --c_out 7 \
            --d_model 64 --num_layers 2 --patch_len 32 --learning_rate 0.0001 --batch_size 4 \
            --train_epochs $train_epochs --patience $patience \
            --des "Ablation_${ablation_tag}" > $log_file 2>&1 &
    fi

    # 3. Pred Len 336
    log_file="${log_dir}/ETTh2_${ablation_tag}_336.log"
    if [ -f "$log_file" ] && tail -n 10 "$log_file" | grep -qi "mse" && tail -n 10 "$log_file" | grep -qi "mae"; then
        echo "  [336] 任务已完成，跳过..."
    else
        echo "  [336] 启动训练 -> $log_file"
        python -u "$ROOT_DIR/run.py" \
            --task_name long_term_forecast --is_training 1 \
            --root_path $root_path --data_path $data_path --model_id ETTh2_${seq_len}_336_ablation_${ablation_tag} \
            --model $model_name --data $data --features M \
            --seq_len $seq_len --label_len $label_len --pred_len 336 \
            --enc_in 7 --dec_in 7 --c_out 7 \
            --d_model 128 --num_layers 2 --patch_len 32 --learning_rate 0.001 --batch_size 4 \
            --train_epochs $train_epochs --patience $patience \
            --des "Ablation_${ablation_tag}" > $log_file 2>&1 &
    fi

    # 4. Pred Len 720
    log_file="${log_dir}/ETTh2_${ablation_tag}_720.log"
    if [ -f "$log_file" ] && tail -n 10 "$log_file" | grep -qi "mse" && tail -n 10 "$log_file" | grep -qi "mae"; then
        echo "  [720] 任务已完成，跳过..."
    else
        echo "  [720] 启动训练 -> $log_file"
        python -u "$ROOT_DIR/run.py" \
            --task_name long_term_forecast --is_training 1 \
            --root_path $root_path --data_path $data_path --model_id ETTh2_${seq_len}_720_ablation_${ablation_tag} \
            --model $model_name --data $data --features M \
            --seq_len $seq_len --label_len $label_len --pred_len 720 \
            --enc_in 7 --dec_in 7 --c_out 7 \
            --d_model 64 --num_layers 4 --patch_len 8 --learning_rate 0.0001 --batch_size 4 \
            --train_epochs $train_epochs --patience $patience \
            --des "Ablation_${ablation_tag}" > $log_file 2>&1 &
    fi
    
    wait
    echo ">>> 本组训练完成: $ablation_tag"
}

run_ablation "MSTFN_Ablation_NoGlobal" "NoGlobal"
run_ablation "MSTFN_Ablation_NoLocal" "NoLocal"
run_ablation "MSTFN_Ablation_NoGate" "NoGate"
run_ablation "MSTFN_Ablation_ChannelMix" "ChannelMix"

echo "ETTh2 消融实验完成!"
