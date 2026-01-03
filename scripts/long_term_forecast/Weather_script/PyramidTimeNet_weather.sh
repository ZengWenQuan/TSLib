#!/bin/bash

export CUDA_VISIBLE_DEVICES=0

model_name=PyramidTimeNet
data_path=weather.csv
data=weather

# PyramidTimeNet specific parameters (轻量化配置，适应21个特征)
pyramid_levels=4
feature_dims="[80,160,320,640]"      # 适中的特征维度，考虑21个输入特征
downsample_ratios="[2,2,2,2]"
level_weights="[1.0,0.8,0.6,0.4]"
head_hidden_dim=160                   # 适中的预测头大小
head_dropout=0.15
consistency_weight=0.25

# Training configuration
seq_len=96
batch_size=16                         # Weather数据集保持中等batch size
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
      --pyramid_levels $pyramid_levels \
      --feature_dims "$feature_dims" \
      --downsample_ratios "$downsample_ratios" \
      --level_weights "$level_weights" \
      --head_hidden_dim $head_hidden_dim \
      --head_dropout $head_dropout \
      --consistency_weight $consistency_weight
done
