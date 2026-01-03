#!/bin/bash

export CUDA_VISIBLE_DEVICES=0

model_name=SmoothCrossFormer
data_path=weather.csv
data=weather

# SmoothCrossFormer specific parameters (Weather数据噪声较多，增加平滑强度)
smooth_window=9
smooth_iterations=4
smooth_patch_size=32
residual_patch_size=8
smooth_layers=4
residual_layers=6
d_model=320
n_heads=8
d_ff=640

# Training configuration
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
      --d_model $d_model \
      --n_heads $n_heads \
      --d_ff $d_ff \
      --smooth_window $smooth_window \
      --smooth_iterations $smooth_iterations \
      --smooth_patch_size $smooth_patch_size \
      --residual_patch_size $residual_patch_size \
      --smooth_layers $smooth_layers \
      --residual_layers $residual_layers
done
