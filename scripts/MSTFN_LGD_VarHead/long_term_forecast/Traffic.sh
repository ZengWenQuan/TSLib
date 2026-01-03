#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

model_name=MSTFN_LGD_VarHead

for pred_len in 96 192 336 720; do
  python -u run.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./dataset/traffic/ \
    --data_path traffic.csv \
    --model_id traffic_96_${pred_len} \
    --model $model_name \
    --data custom \
    --features M \
    --seq_len 96 \
    --pred_len $pred_len \
    --enc_in 862 \
    --c_out 862 \
    --d_model 256 \
    --num_layers 3 \
    --patch_len 16 \
    --dropout 0.1 \
    --des 'Exp' \
    --itr 1
done
