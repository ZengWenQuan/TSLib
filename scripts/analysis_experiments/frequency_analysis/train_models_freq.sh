
# 检查日志文件是否已包含完成标志 (MSE 和 MAE)
check_finished() {
    local log_file=$1
    if [ -f "$log_file" ]; then
        if grep -q "mse:" "$log_file" && grep -q "mae:" "$log_file"; then
            return 0 # 已完成
        fi
    fi
    return 1 # 未完成
}

# 并行执行函数
run_parallel() {
    for cmd in "$@"; do
        eval "$cmd" &
    done
    wait
}

export CUDA_VISIBLE_DEVICES=0

# 定义任务列表
cmds=()

# =================================================================================================
# 1. ChronoMixer
# =================================================================================================
model_name=ChronoMixer
log_file="logs/analysis_experiments/frequency_analysis/${model_name}_ETTh1_96_720.log"

if check_finished "$log_file"; then
    echo "Skipping ${model_name} (Already finished in $log_file)"
else
    echo "Adding ${model_name} to queue..."
    cmd="python -u run.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path ./dataset/ETT-small/ \
      --data_path ETTh1.csv \
      --model_id ETTh1_96_720 \
      --model $model_name \
      --data ETTh1 \
      --features M \
      --seq_len 96 \
      --label_len 48 \
      --pred_len 720 \
      --e_layers 3 \
      --num_layers 2 \
      --d_layers 1 \
      --factor 3 \
      --enc_in 7 \
      --dec_in 7 \
      --c_out 7 \
      --d_model 64 \
      --d_ff 512 \
      --patch_len 24 \
      --learning_rate 0.0001 \
      --dropout 0.1 \
      --batch_size 4 \
      --des 'Exp_Freq_Analysis' \
      --itr 1 > $log_file 2>&1"
    cmds+=("$cmd")
fi

# =================================================================================================
# 2. PatchTST
# =================================================================================================
model_name=PatchTST
log_file="logs/analysis_experiments/frequency_analysis/${model_name}_ETTh1_96_720.log"

if check_finished "$log_file"; then
    echo "Skipping ${model_name} (Already finished in $log_file)"
else
    echo "Adding ${model_name} to queue..."
    cmd="python -u run.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path ./dataset/ETT-small/ \
      --data_path ETTh1.csv \
      --model_id ETTh1_96_720 \
      --model $model_name \
      --data ETTh1 \
      --features M \
      --seq_len 96 \
      --label_len 48 \
      --pred_len 720 \
      --e_layers 1 \
      --d_layers 1 \
      --factor 3 \
      --enc_in 7 \
      --dec_in 7 \
      --c_out 7 \
      --n_heads 16 \
      --des 'Exp_Freq_Analysis' \
      --itr 1 > $log_file 2>&1"
    cmds+=("$cmd")
fi

# =================================================================================================
# 3. DLinear
# =================================================================================================
model_name=DLinear
log_file="logs/analysis_experiments/frequency_analysis/${model_name}_ETTh1_96_720.log"

if check_finished "$log_file"; then
    echo "Skipping ${model_name} (Already finished in $log_file)"
else
    echo "Adding ${model_name} to queue..."
    cmd="python -u run.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path ./dataset/ETT-small/ \
      --data_path ETTh1.csv \
      --model_id ETTh1_96_720 \
      --model $model_name \
      --data ETTh1 \
      --features M \
      --seq_len 96 \
      --label_len 48 \
      --pred_len 720 \
      --e_layers 2 \
      --d_layers 1 \
      --factor 3 \
      --enc_in 7 \
      --dec_in 7 \
      --c_out 7 \
      --des 'Exp_Freq_Analysis' \
      --itr 1 > $log_file 2>&1"
    cmds+=("$cmd")
fi

# =================================================================================================
# 4. TimesNet
# =================================================================================================
model_name=TimesNet
log_file="logs/analysis_experiments/frequency_analysis/${model_name}_ETTh1_96_720.log"

if check_finished "$log_file"; then
    echo "Skipping ${model_name} (Already finished in $log_file)"
else
    echo "Adding ${model_name} to queue..."
    cmd="python -u run.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path ./dataset/ETT-small/ \
      --data_path ETTh1.csv \
      --model_id ETTh1_96_720 \
      --model $model_name \
      --data ETTh1 \
      --features M \
      --seq_len 96 \
      --label_len 48 \
      --pred_len 720 \
      --e_layers 2 \
      --d_layers 1 \
      --d_model 16 \
      --d_ff 32 \
      --top_k 5 \
      --factor 3 \
      --enc_in 7 \
      --dec_in 7 \
      --c_out 7 \
      --des 'Exp_Freq_Analysis' \
      --itr 1 > $log_file 2>&1"
    cmds+=("$cmd")
fi

# =================================================================================================
# 开始并行执行 (Run Parallel)
# =================================================================================================
echo "Starting ${#cmds[@]} tasks in parallel..."
run_parallel "${cmds[@]}"
echo "All tasks finished."
