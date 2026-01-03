#!/bin/bash
PARALLEL_JOBS=${1:-1}
export CUDA_VISIBLE_DEVICES=0

model_name=MSTFN_LGD_VarHead
LOG_DIR="./logs/${model_name}_electricity"
mkdir -p $LOG_DIR

run_task() {
    d_model=$1; num_layers=$2; patch_len=$3; pred_len=$4
    log_file="${LOG_DIR}/dm${d_model}_nl${num_layers}_pl${patch_len}_pred${pred_len}.log"
    echo ">>> start: electricity pred${pred_len} dm${d_model}_nl${num_layers}_pl${patch_len}"

    python -u run.py \
      --task_name long_term_forecast --is_training 1 \
      --root_path ./dataset/electricity/ --data_path electricity.csv \
      --model_id electricity_96_${pred_len}_dm${d_model}_nl${num_layers}_pl${patch_len} \
      --model $model_name --data custom --features M \
      --seq_len 96 --pred_len $pred_len \
      --enc_in 321 --c_out 321 \
      --d_model $d_model --num_layers $num_layers --patch_len $patch_len \
      --dropout 0.1 --des 'HyperSearch' --itr 1 \
      > "$log_file" 2>&1
    
    echo ">>> Finished: electricity pred${pred_len} dm${d_model}_nl${num_layers}_pl${patch_len}"
}

export -f run_task
export model_name LOG_DIR

job_count=0
for pred_len in 720; do
for d_model in 256 512; do
for num_layers in 2 3; do
for patch_len in 8 16 24; do
    run_task $d_model $num_layers $patch_len $pred_len &
    job_count=$((job_count + 1))
    [ $((job_count % PARALLEL_JOBS)) -eq 0 ] && wait
done; done; done; done

wait
echo "=== Completed: 72 combinations ==="
