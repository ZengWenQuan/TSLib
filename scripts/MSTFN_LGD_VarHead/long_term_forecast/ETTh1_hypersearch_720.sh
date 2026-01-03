#!/bin/bash

PARALLEL_JOBS=${1:-4}
export CUDA_VISIBLE_DEVICES=0

model_name=MSTFN_LGD_VarHead
pred_len=720

LOG_DIR="./logs/${model_name}_${pred_len}"
mkdir -p $LOG_DIR

echo "=== MSTFN_LGD_VarHead Hyperparameter Search ==="

run_task() {
    d_model=$1; num_layers=$2; patch_len=$3
    log_file="${LOG_DIR}/dm${d_model}_nl${num_layers}_pl${patch_len}.log"
    
    python -u run.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path ./dataset/ETT-small/ \
      --data_path ETTh1.csv \
      --model_id ETTh1_96_${pred_len}_dm${d_model}_nl${num_layers}_pl${patch_len} \
      --model $model_name \
      --data ETTh1 \
      --features M \
      --seq_len 96 \
      --pred_len $pred_len \
      --d_model $d_model \
      --num_layers $num_layers \
      --patch_len $patch_len \
      --dropout 0.1 \
      --des 'HyperSearch' \
      --itr 1 \
      > "$log_file" 2>&1
    
    echo ">>> Finished: dm${d_model}_nl${num_layers}_pl${patch_len}"
}

export -f run_task
export model_name LOG_DIR pred_len

job_count=0
for d_model in 128 256 512; do
for num_layers in 2 3 4; do
for patch_len in 8 16 24 32; do
    run_task $d_model $num_layers $patch_len &
    job_count=$((job_count + 1))
    [ $((job_count % PARALLEL_JOBS)) -eq 0 ] && wait
done; done; done

wait
echo "=== Completed: 36 combinations ==="
