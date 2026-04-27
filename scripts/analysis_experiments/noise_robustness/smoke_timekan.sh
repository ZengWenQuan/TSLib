#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"
PYTHON_CMD=${PYTHON_CMD:-"conda run -n lamost python"}

${PYTHON_CMD} -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id ETTh1_96_96_TimeKAN_smoke \
  --model TimeKAN \
  --data ETTh1 \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 96 \
  --e_layers 2 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --d_model 16 \
  --d_ff 32 \
  --learning_rate 0.01 \
  --train_epochs 1 \
  --patience 1 \
  --batch_size 128 \
  --num_workers 0 \
  --down_sampling_layers 2 \
  --down_sampling_window 2 \
  --begin_order 0 \
  --des 'Smoke_TimeKAN' \
  --itr 1
