#!/bin/bash
PARALLEL_JOBS=${1:-4}
export CUDA_VISIBLE_DEVICES=0

BASE_LOG_DIR="./logs/sensitivity"
mkdir -p $BASE_LOG_DIR

echo "=== Parameter Sensitivity Analysis (Parallel) ==="
echo "Max parallel jobs: $PARALLEL_JOBS"

# --- Task 1: Patch Length Sensitivity ---
run_patch_len_task() {
    pl=$1
    log_file="${BASE_LOG_DIR}/patch_len_${pl}.log"
    echo "Running patch_len=${pl}..."
    
    python -u run.py \
      --task_name long_term_forecast --is_training 1 \
      --root_path ./dataset/ETT-small/ --data_path ETTh1.csv \
      --model_id ETTh1_96_96_PL${pl} \
      --model MSTFN_LGD_VarHead --data ETTh1 --features M \
      --seq_len 96 --label_len 48 --pred_len 96 \
      --d_model 512 --num_layers 2 --dropout 0.1 --batch_size 4 \
      --patch_len $pl \
      --des 'Sensitivity_PatchLen' --itr 1 \
      > "$log_file" 2>&1
    
    echo "Finished patch_len=${pl}."
}
export -f run_patch_len_task
export BASE_LOG_DIR

# echo "--- Varying Patch Length ---"
# job_count=0
# for pl in 8 12 16 24 32; do
#     run_patch_len_task $pl &
#     job_count=$((job_count + 1))
#     [ $((job_count % PARALLEL_JOBS)) -eq 0 ] && wait
# done
# wait

# --- Task 2: Look-back Window Sensitivity ---
run_seq_len_task() {
    sl=$1
    log_file="${BASE_LOG_DIR}/seq_len_${sl}.log"
    echo "Running seq_len=${sl}..."
    
    python -u run.py \
      --task_name long_term_forecast --is_training 1 \
      --root_path ./dataset/ETT-small/ --data_path ETTh1.csv \
      --model_id ETTh1_${sl}_96_SL${sl} \
      --model MSTFN_LGD_VarHead --data ETTh1 --features M \
      --seq_len $sl --label_len 48 --pred_len 96 \
      --d_model 512 --num_layers 2 --dropout 0.1 --batch_size 4 \
      --patch_len 32 \
      --des 'Sensitivity_SeqLen' --itr 1 \
      > "$log_file" 2>&1
      
    echo "Finished seq_len=${sl}."
}
export -f run_seq_len_task

echo "--- Varying Look-back Window ---"
job_count=0
for sl in 96 192 336 512; do
    run_seq_len_task $sl &
    job_count=$((job_count + 1))
    [ $((job_count % PARALLEL_JOBS)) -eq 0 ] && wait
done
wait

echo "Sensitivity experiments completed."