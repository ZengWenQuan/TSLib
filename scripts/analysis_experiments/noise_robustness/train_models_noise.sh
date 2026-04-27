#!/usr/bin/env bash
set -euo pipefail

# Train ETTh1 checkpoints used by the Gaussian-noise robustness analysis.
# Baselines: ChronoMixer, PatchTST, D2Vformer, TimeKAN, TimeXer.

check_finished() {
    local log_file=$1
    local checkpoint_file=$2
    if [ -f "$log_file" ] && grep -q "mse:" "$log_file" && grep -q "mae:" "$log_file" && [ -f "$checkpoint_file" ]; then
        return 0
    fi
    return 1
}

run_parallel() {
    for cmd in "$@"; do
        eval "$cmd" &
    done
    wait
}

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"
PYTHON_CMD=${PYTHON_CMD:-"conda run --no-capture-output -n lamost python"}
LOG_DIR="logs/analysis_experiments/noise_robustness"
mkdir -p "$LOG_DIR"

cmds=()

# =================================================================================================
# 1. ChronoMixer: keep the previous noise-robustness hyperparameters unchanged.
# =================================================================================================
model_name=ChronoMixer
log_file="${LOG_DIR}/${model_name}_ETTh1_96_96.log"
checkpoint_file="checkpoints/long_term_forecast_ETTh1_96_96_ChronoMixer_ETTh1_ftM_sl96_ll48_pl96_dm32_nh8_el3_dl1_df512_expand2_dc4_fc3_ebtimeF_dtTrue_Exp_Noise_Robustness_0/checkpoint.pth"

if check_finished "$log_file" "$checkpoint_file"; then
    echo "Skipping ${model_name} (Already finished in $log_file)"
else
    echo "Adding ${model_name} to queue..."
    cmd="${PYTHON_CMD} -u run.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path ./dataset/ETT-small/ \
      --data_path ETTh1.csv \
      --model_id ETTh1_96_96 \
      --model $model_name \
      --data ETTh1 \
      --features M \
      --seq_len 96 \
      --label_len 48 \
      --pred_len 96 \
      --e_layers 3 \
      --num_layers 2 \
      --d_layers 1 \
      --factor 3 \
      --enc_in 7 \
      --dec_in 7 \
      --c_out 7 \
      --d_model 32 \
      --d_ff 512 \
      --patch_len 8 \
      --stride 4 \
      --learning_rate 0.001 \
      --batch_size 8 \
      --dropout 0.1 \
      --des 'Exp_Noise_Robustness' \
      --itr 1 > $log_file 2>&1"
    cmds+=("$cmd")
fi

# =================================================================================================
# 2. PatchTST: keep the previous noise-robustness hyperparameters unchanged.
# =================================================================================================
model_name=PatchTST
log_file="${LOG_DIR}/${model_name}_ETTh1_96_96.log"
checkpoint_file="checkpoints/long_term_forecast_ETTh1_96_96_PatchTST_ETTh1_ftM_sl96_ll48_pl96_dm512_nh16_el1_dl1_df2048_expand2_dc4_fc3_ebtimeF_dtTrue_Exp_Noise_Robustness_0/checkpoint.pth"

if check_finished "$log_file" "$checkpoint_file"; then
    echo "Skipping ${model_name} (Already finished in $log_file)"
else
    echo "Adding ${model_name} to queue..."
    cmd="${PYTHON_CMD} -u run.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path ./dataset/ETT-small/ \
      --data_path ETTh1.csv \
      --model_id ETTh1_96_96 \
      --model $model_name \
      --data ETTh1 \
      --features M \
      --seq_len 96 \
      --label_len 48 \
      --pred_len 96 \
      --e_layers 1 \
      --d_layers 1 \
      --factor 3 \
      --enc_in 7 \
      --dec_in 7 \
      --c_out 7 \
      --n_heads 16 \
      --des 'Exp_Noise_Robustness' \
      --itr 1 > $log_file 2>&1"
    cmds+=("$cmd")
fi

# =================================================================================================
# 3. D2Vformer: ETTh1-96 best historical setting (MSE 0.3821):
#    lr=0.001, d_model=256, patch_len=4, stride=2.
# =================================================================================================
model_name=D2Vformer
log_file="${LOG_DIR}/${model_name}_ETTh1_96_96.log"
checkpoint_file="checkpoints/long_term_forecast_ETTh1_96_96_D2Vformer_ETTh1_ftM_sl96_ll48_pl96_dm256_nh3_el2_dl2_df512_expand2_dc4_fc5_ebtimeF_dtTrue_Exp_Noise_Robustness_0/checkpoint.pth"

if check_finished "$log_file" "$checkpoint_file"; then
    echo "Skipping ${model_name} (Already finished in $log_file)"
else
    echo "Adding ${model_name} to queue..."
    cmd="${PYTHON_CMD} -u run.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path ./dataset/ETT-small/ \
      --data_path ETTh1.csv \
      --model_id ETTh1_96_96 \
      --model $model_name \
      --data ETTh1 \
      --features M \
      --seq_len 96 \
      --label_len 48 \
      --pred_len 96 \
      --e_layers 2 \
      --d_layers 2 \
      --factor 5 \
      --enc_in 7 \
      --dec_in 7 \
      --c_out 7 \
      --d_feature 7 \
      --d_mark 4 \
      --d_model 256 \
      --d_ff 512 \
      --n_heads 3 \
      --patch_len 4 \
      --stride 2 \
      --T2V_outmodel 64 \
      --d2v_alpha 0.2 \
      --learning_rate 0.001 \
      --batch_size 32 \
      --dropout 0.05 \
      --des 'Exp_Noise_Robustness' \
      --itr 1 > $log_file 2>&1"
    cmds+=("$cmd")
fi

# =================================================================================================
# 4. TimeKAN: official ETTh1-96 setting from review/baseline/TimeKAN.
# =================================================================================================
model_name=TimeKAN
log_file="${LOG_DIR}/${model_name}_ETTh1_96_96.log"
checkpoint_file="checkpoints/long_term_forecast_ETTh1_96_96_TimeKAN_ETTh1_ftM_sl96_ll0_pl96_dm16_nh4_el2_dl1_df32_expand2_dc4_fc1_ebtimeF_dtTrue_Exp_Noise_Robustness_0/checkpoint.pth"

if check_finished "$log_file" "$checkpoint_file"; then
    echo "Skipping ${model_name} (Already finished in $log_file)"
else
    echo "Adding ${model_name} to queue..."
    cmd="${PYTHON_CMD} -u run.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path ./dataset/ETT-small/ \
      --data_path ETTh1.csv \
      --model_id ETTh1_96_96 \
      --model $model_name \
      --data ETTh1 \
      --features M \
      --seq_len 96 \
      --label_len 0 \
      --pred_len 96 \
      --e_layers 2 \
      --d_layers 1 \
      --factor 1 \
      --enc_in 7 \
      --dec_in 7 \
      --c_out 7 \
      --d_model 16 \
      --d_ff 32 \
      --n_heads 4 \
      --learning_rate 0.01 \
      --lradj TST \
      --pct_start 0.2 \
      --train_epochs 10 \
      --patience 10 \
      --batch_size 128 \
      --down_sampling_layers 2 \
      --down_sampling_window 2 \
      --begin_order 0 \
      --des 'Exp_Noise_Robustness' \
      --itr 1 > $log_file 2>&1"
    cmds+=("$cmd")
fi

# =================================================================================================
# 5. TimeXer: official ETTh1-96 setting from scripts/long_term_forecast/ETT_script/TimeXer_ETTh1.sh.
# =================================================================================================
model_name=TimeXer
log_file="${LOG_DIR}/${model_name}_ETTh1_96_96.log"
checkpoint_file="checkpoints/long_term_forecast_ETTh1_96_96_TimeXer_ETTh1_ftM_sl96_ll48_pl96_dm256_nh8_el1_dl1_df2048_expand2_dc4_fc3_ebtimeF_dtTrue_Exp_Noise_Robustness_0/checkpoint.pth"

if check_finished "$log_file" "$checkpoint_file"; then
    echo "Skipping ${model_name} (Already finished in $log_file)"
else
    echo "Adding ${model_name} to queue..."
    cmd="${PYTHON_CMD} -u run.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path ./dataset/ETT-small/ \
      --data_path ETTh1.csv \
      --model_id ETTh1_96_96 \
      --model $model_name \
      --data ETTh1 \
      --features M \
      --seq_len 96 \
      --label_len 48 \
      --pred_len 96 \
      --e_layers 1 \
      --factor 3 \
      --enc_in 7 \
      --dec_in 7 \
      --c_out 7 \
      --d_model 256 \
      --batch_size 4 \
      --des 'Exp_Noise_Robustness' \
      --itr 1 > $log_file 2>&1"
    cmds+=("$cmd")
fi

echo "Starting ${#cmds[@]} tasks in parallel..."
run_parallel "${cmds[@]}"
echo "All tasks finished."
