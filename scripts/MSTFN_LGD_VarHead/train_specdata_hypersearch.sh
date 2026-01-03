#!/bin/bash

PARALLEL_JOBS=${1:-2} # Default to 2 jobs as 5000 seq_len is memory intensive
export CUDA_VISIBLE_DEVICES=0

model_name=MSTFN_LGD_VarHead
LOG_DIR="./logs/${model_name}_SpecData"
mkdir -p $LOG_DIR

echo "=== MSTFN_LGD_VarHead SpecData Hyperparameter Search ==="
echo "Parallel jobs: $PARALLEL_JOBS"

run_task() {
    d_model=$1; e_layers=$2; patch_len=$3; batch_size=$4
    
    # Construct a log file name
    log_file="${LOG_DIR}/dm${d_model}_el${e_layers}_pl${patch_len}_bs${batch_size}.log"
    
    echo ">>> Starting: d_model=$d_model, e_layers=$e_layers, patch_len=$patch_len, batch_size=$batch_size"
    
    python -u run.py \
      --task_name external_regression \
      --is_training 1 \
      --root_path ./dataset/specData/ \
      --model_id specData_MSTFN_LGD_VarHead_dm${d_model}_el${e_layers}_pl${patch_len}_bs${batch_size} \
      --model $model_name \
      --data specdata \
      --features S \
      --seq_len 5000 \
      --pred_len 4 \
      --enc_in 1 \
      --c_out 1 \
      --d_model $d_model \
      --d_ff 512 \
      --n_heads 4 \
      --e_layers $e_layers \
      --patch_len $patch_len \
      --dropout 0.1 \
      --batch_size $batch_size \
      --train_epochs 20 \
      --patience 5 \
      --learning_rate 0.001 \
      --itr 1 \
      --inverse \
      --des 'specData_hypersearch' \
      > "$log_file" 2>&1
    
    echo ">>> Finished: dm${d_model}_el${e_layers}_pl${patch_len}_bs${batch_size}"
}

export -f run_task
export model_name LOG_DIR

job_count=0

# Hyperparameter search space
# d_model: 128, 256
# e_layers: 2, 3
# patch_len: 48, 96, 192 (Given seq_len 5000, larger patches reduce token count)
# batch_size: 16, 32

for d_model in 128 256; do
for e_layers in 2 3; do
for patch_len in 48 96 192; do
for batch_size in 4 8 16 32; do
    
    run_task $d_model $e_layers $patch_len $batch_size &
    job_count=$((job_count + 1))
    
    # Control parallelism
    if [ $((job_count % PARALLEL_JOBS)) -eq 0 ]; then
        wait
    fi
    
done; done; done; done

wait
echo "=== Completed: Hyperparameter search finished ==="
echo "Logs saved in: $LOG_DIR"
