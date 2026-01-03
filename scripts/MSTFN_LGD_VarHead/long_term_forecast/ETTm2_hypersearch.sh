#!/bin/bash
PARALLEL_JOBS=${1:-4}
export CUDA_VISIBLE_DEVICES=0

model_name=MSTFN_LGD_VarHead
LOG_DIR="./logs/${model_name}_ettm2"
mkdir -p $LOG_DIR
mkdir -p "$LOG_DIR/96"
mkdir -p "$LOG_DIR/192"
mkdir -p "$LOG_DIR/336"
mkdir -p "$LOG_DIR/720"
run_task() {
    d_model=$1; num_layers=$2; patch_len=$3; pred_len=$4
    log_file="${LOG_DIR}/${pred_len}/dm${d_model}_nl${num_layers}_pl${patch_len}.log"
    
    python -u run.py \
      --task_name long_term_forecast --is_training 1 \
      --root_path ./dataset/ETT-small/ --data_path ETTm2.csv \
      --model_id ETTm2_96_${pred_len}_dm${d_model}_nl${num_layers}_pl${patch_len} \
      --model $model_name --data ETTm2 --features M \
      --seq_len 96 --pred_len $pred_len \
      --enc_in 7 --c_out 7 \
      --d_model $d_model --num_layers $num_layers --patch_len $patch_len \
      --dropout 0.1 --des 'HyperSearch' --itr 1 \
      > "$log_file" 2>&1
    
    echo ">>> Finished: ETTm2 pred${pred_len} dm${d_model}_nl${num_layers}_pl${patch_len}"
}

export -f run_task
export model_name LOG_DIR

job_count=0
for pred_len in 96 , 192 ,336,720; do
for d_model in 256 512; do
for num_layers in 2 3; do
for patch_len in 8 16 24; do
    run_task $d_model $num_layers $patch_len $pred_len &
    job_count=$((job_count + 1))
    [ $((job_count % PARALLEL_JOBS)) -eq 0 ] && wait
done; done; done; done

wait
echo "=== Completed: 12 combinations for ETTm2 ==="
