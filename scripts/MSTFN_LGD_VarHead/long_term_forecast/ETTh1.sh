#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

model_name=MSTFN_Ablation_GlobalAttn_NoPool

for pred_len in 96 192 336 720; do
  python -u run.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./dataset/ETT-small/ \
    --data_path ETTh1.csv \
    --model_id ETTh1_96_${pred_len} \
    --model $model_name \
    --data ETTh1 \
    --features M \
    --seq_len 96 \
    --pred_len $pred_len \
    --d_model 256 \
    --num_layers 3 \
    --patch_len 16 \
    --dropout 0.1 \
    --des 'Exp' \
    --batch_size 8\
    --itr 1
done
