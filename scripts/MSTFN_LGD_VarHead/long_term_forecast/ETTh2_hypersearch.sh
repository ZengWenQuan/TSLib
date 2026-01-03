#!/bin/bash
PARALLEL_JOBS=${1:-4}
export CUDA_VISIBLE_DEVICES=0

model_name=MSTFN_LGD_VarHead
LOG_DIR="./logs/${model_name}_etth2"
mkdir -p $LOG_DIR
mkdir -p "$LOG_DIR/96"
mkdir -p "$LOG_DIR/192"
mkdir -p "$LOG_DIR/336"
mkdir -p "$LOG_DIR/720"
run_task() {
    d_model=$1; num_layers=$2; patch_len=$3; pred_len=$4
    log_file="${LOG_DIR}/${pred_len}/dm${d_model}_nl${num_layers}_pl${patch_len}.log"
    task_id="pred${pred_len}_dm${d_model}_nl${num_layers}_pl${patch_len}"

    echo ">>> Starting: $task_id"
    
    MAX_RETRIES=3
    RETRY_COUNT=0

    while true; do
        # Overwrite log file for a clean run
        : > "$log_file" 

        python -u run.py \
          --task_name long_term_forecast --is_training 1 \
          --root_path ./dataset/ETT-small/ --data_path ETTh2.csv \
          --model_id ETTh2_96_${pred_len}_dm${d_model}_nl${num_layers}_pl${patch_len} \
          --model $model_name --data ETTh2 --features M \
          --seq_len 96 --pred_len $pred_len \
          --enc_in 7 --c_out 7 \
          --d_model $d_model --num_layers $num_layers --patch_len $patch_len \
          --dropout 0.1 --des 'HyperSearch' --itr 1 \
          >> "$log_file" 2>&1

        # Check for success marker in the log file
        if grep -q "mae" "$log_file"; then
            echo ">>> Finished (success confirmed): $task_id"
            break # Success, exit the loop
        else
            # Failure or killed before completion
            RETRY_COUNT=$((RETRY_COUNT + 1))
            if [ $RETRY_COUNT -le $MAX_RETRIES ]; then
                echo "--- Log check failed for task. Attempt $RETRY_COUNT/$MAX_RETRIES. Restarting: $task_id ---"
                sleep 5
            else
                echo "--- Log check failed for task. Max retries ($MAX_RETRIES) exceeded. Not restarting: $task_id ---"
                break # Exit loop after max retries
            fi
        fi
    done
}

export -f run_task
export model_name LOG_DIR

job_count=0
for pred_len in 96 192 336 720; do
for d_model in 256 512; do
for num_layers in 2 3; do
for patch_len in 8 16 24; do
    run_task $d_model $num_layers $patch_len $pred_len &
    job_count=$((job_count + 1))
    [ $((job_count % PARALLEL_JOBS)) -eq 0 ] && wait
done; done; done; done

wait
echo "=== Completed: 12 combinations for ETTh2 ==="
