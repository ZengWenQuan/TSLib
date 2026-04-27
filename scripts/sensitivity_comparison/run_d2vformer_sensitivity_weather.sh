#!/bin/bash
set -u

PARALLEL_JOBS=${1:-2}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

# Use the lamost environment by default. Override with:
#   PYTHON_CMD="python" bash scripts/sensitivity_comparison/run_d2vformer_sensitivity_weather.sh
PYTHON_CMD=${PYTHON_CMD:-"/root/miniconda3/envs/lamost/bin/python"}

BASE_LOG_DIR="./logs/sensitivity_comparison_weather"
mkdir -p $BASE_LOG_DIR

check_finished() {
    local log_file=$1
    if [ -f "$log_file" ] && grep -q "mse:" "$log_file" && grep -q "mae:" "$log_file"; then
        return 0
    fi
    return 1
}
export -f check_finished

echo "=== Starting D2Vformer Sensitivity Analysis on Weather Dataset ==="
echo "Max parallel jobs: $PARALLEL_JOBS"
echo "Python command: $PYTHON_CMD"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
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

# D2Vformer Weather best hyperparameters from
# review/baseline/D2Vformer/code/logs/best_results.csv
D_MODEL=510
D_FF=1024
DROPOUT=0.05
BATCH_SIZE=32
LEARNING_RATE=0.0005
TRAIN_EPOCHS=10
PATIENCE=3
NUM_WORKERS=0
T2V_OUTMODEL=64
D2V_ALPHA=0.2
D_MARK=4

run_patch_len_task() {
    pl=$1
    stride=$((pl / 2))
    if [ "$stride" -lt 1 ]; then stride=1; fi

    log_file="${BASE_LOG_DIR}/D2Vformer_patch_len_${pl}.log"
    if check_finished "$log_file"; then
        echo "Skipping D2Vformer with patch_len=${pl} (already finished in ${log_file})."
        return 0
    fi

    echo "Running D2Vformer with patch_len=${pl}, stride=${stride}..."

    $PYTHON_CMD -u run.py \
      --task_name long_term_forecast --is_training 1 \
      --root_path $DATASET_PATH --data_path $DATA_FILE \
      --model_id weather_${PRED_LEN}_D2Vformer_PL${pl} \
      --model D2Vformer --data $DATA_NAME --features $FEATURES \
      --seq_len 96 --label_len $LABEL_LEN --pred_len $PRED_LEN \
      --enc_in $ENC_IN --dec_in $DEC_IN --c_out $C_OUT \
      --d_model $D_MODEL --d_ff $D_FF --dropout $DROPOUT \
      --batch_size $BATCH_SIZE --learning_rate $LEARNING_RATE \
      --train_epochs $TRAIN_EPOCHS --patience $PATIENCE --num_workers $NUM_WORKERS \
      --patch_len $pl --stride $stride \
      --d_mark $D_MARK --T2V_outmodel $T2V_OUTMODEL --d2v_alpha $D2V_ALPHA \
      --des "Sens_PatchLen_D2Vformer" --itr 1 \
      > "$log_file" 2>&1

    echo "Finished D2Vformer with patch_len=${pl}. Log: ${log_file}"
}
export -f run_patch_len_task

run_seq_len_task() {
    sl=$1
    patch_len=4
    stride=2

    log_file="${BASE_LOG_DIR}/D2Vformer_seq_len_${sl}.log"
    if check_finished "$log_file"; then
        echo "Skipping D2Vformer with seq_len=${sl} (already finished in ${log_file})."
        return 0
    fi

    echo "Running D2Vformer with seq_len=${sl}, patch_len=${patch_len}, stride=${stride}..."

    $PYTHON_CMD -u run.py \
      --task_name long_term_forecast --is_training 1 \
      --root_path $DATASET_PATH --data_path $DATA_FILE \
      --model_id weather_${sl}_${PRED_LEN}_D2Vformer_SL${sl} \
      --model D2Vformer --data $DATA_NAME --features $FEATURES \
      --seq_len $sl --label_len $LABEL_LEN --pred_len $PRED_LEN \
      --enc_in $ENC_IN --dec_in $DEC_IN --c_out $C_OUT \
      --d_model $D_MODEL --d_ff $D_FF --dropout $DROPOUT \
      --batch_size $BATCH_SIZE --learning_rate $LEARNING_RATE \
      --train_epochs $TRAIN_EPOCHS --patience $PATIENCE --num_workers $NUM_WORKERS \
      --patch_len $patch_len --stride $stride \
      --d_mark $D_MARK --T2V_outmodel $T2V_OUTMODEL --d2v_alpha $D2V_ALPHA \
      --des "Sens_SeqLen_D2Vformer" --itr 1 \
      > "$log_file" 2>&1

    echo "Finished D2Vformer with seq_len=${sl}. Log: ${log_file}"
}
export -f run_seq_len_task

export PYTHON_CMD BASE_LOG_DIR DATASET_PATH DATA_FILE DATA_NAME FEATURES
export ENC_IN DEC_IN C_OUT PRED_LEN LABEL_LEN
export D_MODEL D_FF DROPOUT BATCH_SIZE LEARNING_RATE TRAIN_EPOCHS PATIENCE NUM_WORKERS
export T2V_OUTMODEL D2V_ALPHA D_MARK

echo "--- [1/2] Varying Patch Length for D2Vformer ---"
job_count=0
for pl in 4 8 12 16 32 48; do
  run_patch_len_task $pl &
  job_count=$((job_count + 1))
  if [ $((job_count % PARALLEL_JOBS)) -eq 0 ]; then wait; fi
done
wait

echo "--- [2/2] Varying Look-back Window for D2Vformer ---"
job_count=0
for sl in 96 192 336 512 720; do
  run_seq_len_task $sl &
  job_count=$((job_count + 1))
  if [ $((job_count % PARALLEL_JOBS)) -eq 0 ]; then wait; fi
done
wait

echo "=== D2Vformer sensitivity experiments on Weather dataset completed. Logs are in ${BASE_LOG_DIR} ==="
