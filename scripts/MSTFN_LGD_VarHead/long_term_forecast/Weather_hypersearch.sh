#!/bin/bash

PARALLEL_JOBS=${1:-4}
export CUDA_VISIBLE_DEVICES=0

model_name=MSTFN_LGD_VarHead
LOG_DIR="./logs/${model_name}_Weather"
mkdir -p $LOG_DIR

# 为每个预测长度创建子目录
for pred_len in 96 192 336 720; do
    mkdir -p "$LOG_DIR/${pred_len}"
done

echo "=== MSTFN_LGD_VarHead Weather Hyperparameter Search ==="
echo "Prediction lengths: 96, 192, 336, 720"
echo "Parallel jobs: $PARALLEL_JOBS"

run_task() {
    d_model=$1; num_layers=$2; patch_len=$3; pred_len=$4; batch_size=$5
    log_file="${LOG_DIR}/${pred_len}/dm${d_model}_nl${num_layers}_pl${patch_len}_bs${batch_size}.log"
    
    echo ">>> Starting: pred_len=$pred_len, d_model=$d_model, num_layers=$num_layers, patch_len=$patch_len, batch_size=$batch_size"
    
    python -u run.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path ./dataset/weather/ \
      --data_path weather.csv \
      --model_id Weather_96_${pred_len}_dm${d_model}_nl${num_layers}_pl${patch_len}_bs${batch_size} \
      --model $model_name \
      --data custom \
      --features M \
      --seq_len 96 \
      --label_len 48 \
      --pred_len $pred_len \
      --enc_in 21 \
      --dec_in 21 \
      --c_out 21 \
      --des 'HyperSearch' \
      --d_model $d_model \
      --num_layers $num_layers \
      --patch_len $patch_len \
      --batch_size $batch_size \
      --dropout 0.1 \
      --train_epochs 10 \
      --patience 3 \
      --itr 1 \
      > "$log_file" 2>&1
    
    echo ">>> Finished: pred${pred_len}_dm${d_model}_nl${num_layers}_pl${patch_len}_bs${batch_size}"
}

export -f run_task
export model_name LOG_DIR

job_count=0
for pred_len in 96 192 336 720; do
for d_model in 256 512 1024; do
for num_layers in 2 3; do
for patch_len in 8 16 24; do
for batch_size in 8 16 32; do
    run_task $d_model $num_layers $patch_len $pred_len $batch_size &
    job_count=$((job_count + 1))
    
    # 控制并行数
    if [ $((job_count % PARALLEL_JOBS)) -eq 0 ]; then
        wait
    fi
done; done; done; done; done

wait
echo "=== Completed: 270 combinations (4x3x2x3x3) ==="
echo "Logs organized by prediction length in: $LOG_DIR/{96,192,336,720}/"
