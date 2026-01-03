#!/bin/bash

export CUDA_VISIBLE_DEVICES=0

model_name=MultiScaleTwinFormer
data_path=weather.csv
data=weather

seq_len=96
batch_size=16
learning_rate=0.0001
train_epochs=10
patience=3

for pred_len in 96 192 336 720
do
    python -u run.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path ./dataset/weather/ \
      --data_path $data_path \
      --model_id ${data}_${seq_len}_${pred_len} \
      --model $model_name \
      --data $data \
      --features M \
      --seq_len $seq_len \
      --label_len 48 \
      --pred_len $pred_len \
      --enc_in 21 \
      --dec_in 21 \
      --c_out 21 \
      --des 'Exp' \
      --itr 1 \
      --batch_size $batch_size \
      --learning_rate $learning_rate \
      --train_epochs $train_epochs \
      --patience $patience \
      --patch_sizes "[4,8,16,32]" \
      --d_models "[160,160,160,160]" \
      --branch_layers "[3,3,4,4]"
done
