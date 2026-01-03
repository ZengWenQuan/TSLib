#!/bin/bash

# Max parallel jobs
PARALLEL_JOBS=${1:-4}
export CUDA_VISIBLE_DEVICES=0

# Log directory
LOG_DIR="./logs/baseline_repro"
mkdir -p $LOG_DIR

echo "=== Baseline Reproduction Script ==="
echo "Parallel jobs: $PARALLEL_JOBS"
echo "Logs will be saved to: $LOG_DIR"

# Function to run a task
run_task() {
    model_name=$1
    script_content=$2
    log_file="${LOG_DIR}/${model_name}_run.log"
    
    echo "Running $model_name ..."
    # Execute the command passed as argument
    eval "$script_content" > "$log_file" 2>&1
    
    echo "Finished $model_name"
}

export -f run_task
export LOG_DIR

job_count=0

# --- 1. iTransformer (ICLR 2024) ---
# ETTh1 96->96, 192, 336, 720
for pred_len in 96 192 336 720; do
    cmd="python -u run.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path ./dataset/ETT-small/ \
      --data_path ETTh1.csv \
      --model_id ETTh1_96_${pred_len} \
      --model iTransformer \
      --data ETTh1 \
      --features M \
      --seq_len 96 \
      --label_len 48 \
      --pred_len ${pred_len} \
      --e_layers 2 \
      --d_layers 1 \
      --factor 3 \
      --enc_in 7 \
      --dec_in 7 \
      --c_out 7 \
      --des 'Exp' \
      --d_model 512 \
      --d_ff 512 \
      --batch_size 32 \
      --learning_rate 0.0005 \
      --itr 1"
    
    run_task "iTransformer_ETTh1_${pred_len}" "$cmd" &
    job_count=$((job_count + 1))
    [ $((job_count % PARALLEL_JOBS)) -eq 0 ] && wait
done

# --- 2. PatchTST (ICLR 2023) ---
for pred_len in 96 192 336 720; do
    cmd="python -u run.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path ./dataset/ETT-small/ \
      --data_path ETTh1.csv \
      --model_id ETTh1_96_${pred_len} \
      --model PatchTST \
      --data ETTh1 \
      --features M \
      --seq_len 96 \
      --label_len 48 \
      --pred_len ${pred_len} \
      --e_layers 3 \
      --d_layers 1 \
      --factor 3 \
      --enc_in 7 \
      --dec_in 7 \
      --c_out 7 \
      --des 'Exp' \
      --n_heads 4 \
      --batch_size 32 \
      --itr 1"
      
    run_task "PatchTST_ETTh1_${pred_len}" "$cmd" &
    job_count=$((job_count + 1))
    [ $((job_count % PARALLEL_JOBS)) -eq 0 ] && wait
done

# --- 3. TimeXer (NeurIPS 2024) ---
for pred_len in 96 192 336 720; do
    cmd="python -u run.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path ./dataset/ETT-small/ \
      --data_path ETTh1.csv \
      --model_id ETTh1_96_${pred_len} \
      --model TimeXer \
      --data ETTh1 \
      --features M \
      --seq_len 96 \
      --label_len 48 \
      --pred_len ${pred_len} \
      --e_layers 2 \
      --d_layers 1 \
      --factor 3 \
      --enc_in 7 \
      --dec_in 7 \
      --c_out 7 \
      --des 'Exp' \
      --d_model 256 \
      --d_ff 512 \
      --batch_size 32 \
      --itr 1"
      
    run_task "TimeXer_ETTh1_${pred_len}" "$cmd" &
    job_count=$((job_count + 1))
    [ $((job_count % PARALLEL_JOBS)) -eq 0 ] && wait
done

# --- 4. DLinear (AAAI 2023) ---
for pred_len in 96 192 336 720; do
    cmd="python -u run.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path ./dataset/ETT-small/ \
      --data_path ETTh1.csv \
      --model_id ETTh1_96_${pred_len} \
      --model DLinear \
      --data ETTh1 \
      --features M \
      --seq_len 96 \
      --label_len 48 \
      --pred_len ${pred_len} \
      --enc_in 7 \
      --des 'Exp' \
      --itr 1"
      
    run_task "DLinear_ETTh1_${pred_len}" "$cmd" &
    job_count=$((job_count + 1))
    [ $((job_count % PARALLEL_JOBS)) -eq 0 ] && wait
done

# --- 5. TimesNet (ICLR 2023) ---
for pred_len in 96 192 336 720; do
    cmd="python -u run.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path ./dataset/ETT-small/ \
      --data_path ETTh1.csv \
      --model_id ETTh1_96_${pred_len} \
      --model TimesNet \
      --data ETTh1 \
      --features M \
      --seq_len 96 \
      --label_len 48 \
      --pred_len ${pred_len} \
      --e_layers 2 \
      --d_layers 1 \
      --factor 3 \
      --enc_in 7 \
      --dec_in 7 \
      --c_out 7 \
      --d_model 32 \
      --d_ff 32 \
      --top_k 5 \
      --des 'Exp' \
      --itr 1"
      
    run_task "TimesNet_ETTh1_${pred_len}" "$cmd" &
    job_count=$((job_count + 1))
    [ $((job_count % PARALLEL_JOBS)) -eq 0 ] && wait
done

# --- 6. Autoformer (NeurIPS 2021) ---
for pred_len in 96 192 336 720; do
    cmd="python -u run.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path ./dataset/ETT-small/ \
      --data_path ETTh1.csv \
      --model_id ETTh1_96_${pred_len} \
      --model Autoformer \
      --data ETTh1 \
      --features M \
      --seq_len 96 \
      --label_len 48 \
      --pred_len ${pred_len} \
      --e_layers 2 \
      --d_layers 1 \
      --factor 3 \
      --enc_in 7 \
      --dec_in 7 \
      --c_out 7 \
      --des 'Exp' \
      --itr 1"
      
    run_task "Autoformer_ETTh1_${pred_len}" "$cmd" &
    job_count=$((job_count + 1))
    [ $((job_count % PARALLEL_JOBS)) -eq 0 ] && wait
done

wait
echo "All baseline reproduction tasks completed."