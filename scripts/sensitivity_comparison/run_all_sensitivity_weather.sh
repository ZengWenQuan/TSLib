#!/bin/bash
PARALLEL_JOBS=${1:-2}
export CUDA_VISIBLE_DEVICES=0

BASE_LOG_DIR="./logs/sensitivity_comparison_weather"
mkdir -p $BASE_LOG_DIR

echo "=== Starting Sensitivity Analysis Comparison on Weather Dataset ==="
echo "Max parallel jobs: $PARALLEL_JOBS"
echo "Log directory: $BASE_LOG_DIR"

# Common parameters for Weather dataset
DATASET_PATH="./dataset/weather/"
DATA_FILE="weather.csv"
DATA_NAME="custom" 
FEATURES="M"
ENC_IN=21
DEC_IN=21
C_OUT=21
PRED_LEN=96
LABEL_LEN=48

# =================================================================
# Task 1: Patch Length Sensitivity Analysis
# =================================================================

run_patch_len_task() {
    model_name=$1
    pl=$2
    
    # --- Set model-specific optimal hyperparameters for Weather ---
    case $model_name in
      "MSTFN_LGD_VarHead")
        # Updated user-provided parameters
        d_model=1024; e_layers=3; d_layers=1; n_heads=8; d_ff=2048; dropout=0.1; bs=16; extra_args="--num_layers 3" ;;
      "PatchTST")
        # Based on PatchTST_weather.sh
        d_model=512; e_layers=2; d_layers=1; n_heads=4; d_ff=2048; dropout=0.1; bs=128; extra_args="--n_heads $n_heads --e_layers $e_layers" ;;
      "TimeXer")
        # Based on TimeXer_weather.sh
        d_model=256; e_layers=1; d_layers=1; n_heads=8; d_ff=512; dropout=0.1; bs=32; extra_args="--n_heads $n_heads --e_layers $e_layers" ;;
      "TimeFilter")
        # Based on TimeFliter.sh
        d_model=128; e_layers=2; d_layers=1; n_heads=8; d_ff=256; dropout=0.3; bs=32; learning_rate=0.0005; extra_args="--learning_rate $learning_rate" ;;
    esac

    log_file="${BASE_LOG_DIR}/${model_name}_patch_len_${pl}.log"
    echo "Running ${model_name} with patch_len=${pl}..."

    python -u run.py \
      --task_name long_term_forecast --is_training 1 \
      --root_path $DATASET_PATH --data_path $DATA_FILE \
      --model_id weather_${PRED_LEN}_${model_name}_PL${pl} \
      --model $model_name --data $DATA_NAME --features $FEATURES \
      --seq_len 96 --label_len $LABEL_LEN --pred_len $PRED_LEN \
      --enc_in $ENC_IN --dec_in $DEC_IN --c_out $C_OUT \
      --d_model $d_model --d_ff $d_ff --dropout $dropout --batch_size $bs \
      --patch_len $pl \
      --des "Sens_PatchLen_${model_name}" --itr 1 $extra_args \
      > "$log_file" 2>&1
    
    echo "Finished ${model_name} with patch_len=${pl}."
}
export -f run_patch_len_task
export BASE_LOG_DIR DATASET_PATH DATA_FILE DATA_NAME FEATURES PRED_LEN LABEL_LEN ENC_IN DEC_IN C_OUT

echo "--- [1/2] Varying Patch Length for MSTFN, PatchTST, TimeXer, TimeFilter ---"
job_count=0
for model in MSTFN_LGD_VarHead PatchTST TimeXer TimeFilter; do
  for pl in 8 16 24 32 48; do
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
    
    # --- Set model-specific optimal hyperparameters for Weather ---
    case $model_name in
      "MSTFN_LGD_VarHead")
        # Updated user-provided parameters, using patch_len=8 as base
        d_model=1024; e_layers=3; d_layers=1; n_heads=8; d_ff=2048; dropout=0.1; bs=16; patch_len=8; extra_args="--num_layers 3" ;;
      "PatchTST")
        d_model=512; e_layers=2; d_layers=1; n_heads=4; d_ff=2048; dropout=0.1; bs=128; patch_len=16; extra_args="--n_heads $n_heads --e_layers $e_layers" ;;
      "TimeXer")
        d_model=256; e_layers=1; d_layers=1; n_heads=8; d_ff=512; dropout=0.1; bs=32; patch_len=16; extra_args="--n_heads $n_heads --e_layers $e_layers" ;;
      "TimeFilter")
        d_model=128; e_layers=2; d_layers=1; n_heads=8; d_ff=256; dropout=0.3; bs=32; patch_len=48; learning_rate=0.0005; extra_args="--learning_rate $learning_rate" ;;
      "DLinear")
        d_model=512; dropout=0.1; bs=16; patch_len=16; extra_args="" ;;
    esac

    log_file="${BASE_LOG_DIR}/${model_name}_seq_len_${sl}.log"
    echo "Running ${model_name} with seq_len=${sl}..."

    python -u run.py \
      --task_name long_term_forecast --is_training 1 \
      --root_path $DATASET_PATH --data_path $DATA_FILE \
      --model_id weather_${sl}_${PRED_LEN}_${model_name}_SL${sl} \
      --model $model_name --data $DATA_NAME --features $FEATURES \
      --seq_len $sl --label_len $LABEL_LEN --pred_len $PRED_LEN \
      --enc_in $ENC_IN --dec_in $DEC_IN --c_out $C_OUT \
      --d_model $d_model --d_ff $d_ff \
      --dropout $dropout --batch_size $bs \
      --patch_len $patch_len \
      --des "Sens_SeqLen_${model_name}" --itr 1 $extra_args \
      > "$log_file" 2>&1
      
    echo "Finished ${model_name} with seq_len=${sl}."
}
export -f run_seq_len_task

echo "--- [2/2] Varying Look-back Window for all 5 models ---"
job_count=0
for model in MSTFN_LGD_VarHead PatchTST TimeXer TimeFilter DLinear; do
  for sl in 48 96 192 336 512 720; do
    run_seq_len_task $model $sl &
    job_count=$((job_count + 1))
    if [ $((job_count % PARALLEL_JOBS)) -eq 0 ]; then wait; fi
  done
done
wait

echo "=== All sensitivity experiments on Weather dataset completed. Logs are in ${BASE_LOG_DIR} ==="
