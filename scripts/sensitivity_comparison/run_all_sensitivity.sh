#!/bin/bash
PARALLEL_JOBS=${1:-4}
export CUDA_VISIBLE_DEVICES=0

BASE_LOG_DIR="./logs/sensitivity_comparison"
mkdir -p $BASE_LOG_DIR

echo "=== Starting Sensitivity Analysis Comparison (with Full Optimal Hyperparameters) ==="
echo "Max parallel jobs: $PARALLEL_JOBS"
echo "Log directory: $BASE_LOG_DIR"

# Common parameters
DATASET_PATH="./dataset/ETT-small/"
DATA_FILE="ETTh1.csv"
DATA_NAME="ETTh1"
FEATURES="M"
PRED_LEN=96
LABEL_LEN=48

# =================================================================
# Task 1: Patch Length Sensitivity Analysis
# =================================================================

run_patch_len_task() {
    model_name=$1
    pl=$2
    
    # --- Set model-specific optimal hyperparameters ---
    # These are derived from the respective scripts in scripts/long_term_forecast/ETT_script/
    case $model_name in
      "MSTFN_LGD_VarHead")
        # Your provided best params
        d_model=512; e_layers=2; d_layers=1; n_heads=8; d_ff=2048; dropout=0.1; bs=4; extra_args="--num_layers 2" ;; 
      "PatchTST")
        # From PatchTST_ETTh1.sh for pred_len=96
        d_model=512; e_layers=1; d_layers=1; n_heads=2; d_ff=2048; dropout=0.1; bs=128; extra_args="--n_heads $n_heads --e_layers $e_layers" ;; 
      "TimeXer")
        # From TimeXer_ETTh1.sh for pred_len=96
        d_model=256; e_layers=1; d_layers=1; n_heads=8; d_ff=2048; dropout=0.1; bs=4; extra_args="--n_heads $n_heads --e_layers $e_layers" ;; 
    esac

    log_file="${BASE_LOG_DIR}/${model_name}_patch_len_${pl}.log"
    echo "Running ${model_name} with patch_len=${pl}..."

    python -u run.py \
      --task_name long_term_forecast --is_training 1 \
      --root_path $DATASET_PATH --data_path $DATA_FILE \
      --model_id ${DATA_NAME}_${PRED_LEN}_${model_name}_PL${pl} \
      --model $model_name --data $DATA_NAME --features $FEATURES \
      --seq_len 96 --label_len $LABEL_LEN --pred_len $PRED_LEN \
      --d_model $d_model --d_ff $d_ff --dropout $dropout --batch_size $bs \
      --patch_len $pl \
      --des "Sens_PatchLen_${model_name}" --itr 1 $extra_args \
      > "$log_file" 2>&1
    
    echo "Finished ${model_name} with patch_len=${pl}."
}
export -f run_patch_len_task
export BASE_LOG_DIR DATASET_PATH DATA_FILE DATA_NAME FEATURES PRED_LEN LABEL_LEN

echo "--- [1/2] Varying Patch Length for MSTFN, PatchTST, TimeXer ---"
job_count=0
# MSTFN_LGD_VarHead  TimeXer
for model in MSTFN_LGD_VarHead; do
  for pl in 48; do
    run_patch_len_task $model $pl &
    job_count=$((job_count + 1))
    if [ $((job_count % PARALLEL_JOBS)) -eq 0 ]; then wait; fi
  done
done
wait

# =================================================================
# Task 2: Look-back Window Sensitivity Analysis
# =================================================================

run_seq_len_task() {
    model_name=$1
    sl=$2
    
    # --- Set model-specific optimal hyperparameters ---
    case $model_name in
      "MSTFN_LGD_VarHead")
        d_model=512; e_layers=2; d_layers=1; n_heads=8; d_ff=2048; dropout=0.1; bs=4; patch_len=32; extra_args="--num_layers 2" ;; 
      "PatchTST")
        d_model=512; e_layers=1; d_layers=1; n_heads=2; d_ff=2048; dropout=0.1; bs=128; patch_len=16; extra_args="--n_heads $n_heads --e_layers $e_layers" ;; 
      "TimeXer")
        d_model=256; e_layers=1; d_layers=1; n_heads=8; d_ff=2048; dropout=0.1; bs=4; patch_len=16; extra_args="--n_heads $n_heads --e_layers $e_layers" ;; 
      "DLinear")
        # DLinear has fewer relevant hyperparameters
        d_model=512; dropout=0.1; bs=32; patch_len=16; extra_args="" ;; 
    esac

    log_file="${BASE_LOG_DIR}/${model_name}_seq_len_${sl}.log"
    echo "Running ${model_name} with seq_len=${sl}..."

    python -u run.py \
      --task_name long_term_forecast --is_training 1 \
      --root_path $DATASET_PATH --data_path $DATA_FILE \
      --model_id ${DATA_NAME}_${sl}_${PRED_LEN}_${model_name}_SL${sl} \
      --model $model_name --data $DATA_NAME --features $FEATURES \
      --seq_len $sl --label_len $LABEL_LEN --pred_len $PRED_LEN \
      --d_model $d_model \
      --dropout $dropout --batch_size $bs \
      --patch_len $patch_len \
      --des "Sens_SeqLen_${model_name}" --itr 1 $extra_args \
      > "$log_file" 2>&1
      
    echo "Finished ${model_name} with seq_len=${sl}."
}
export -f run_seq_len_task

# echo "--- [2/2] Varying Look-back Window for all 4 models ---"
# job_count=0
# for model in MSTFN_LGD_VarHead PatchTST TimeXer DLinear; do
#   for sl in 512 720 ; do
#     run_seq_len_task $model $sl &
#     job_count=$((job_count + 1))
#     if [ $((job_count % PARALLEL_JOBS)) -eq 0 ]; then wait; fi
#   done
# done
# wait

# echo "=== All sensitivity experiments completed. Logs are in ${BASE_LOG_DIR} ==="
