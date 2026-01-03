export CUDA_VISIBLE_DEVICES=0

model_name=HDFTSR

python -u run.py \
  --task_name anomaly_detection \
  --is_training 1 \
  --root_path ./dataset/PSM/ \
  --data_path PSM_train.csv \
  --model_id PSM \
  --model $model_name \
  --data PSM \
  --features M \
  --seq_len 100 \
  --pred_len 0 \
  --e_layers 3 \
  --enc_in 25 \
  --c_out 25 \
  --d_model 256 \
  --batch_size 128 \
  --learning_rate 0.0005 \
  --dropout 0.1 \
  --anomaly_ratio 1.0 \
  --use_freq 1 \
  --use_local_attn 1 \
  --local_window 25 \
  --use_norm 0 \
  --train_epochs 10 \
  --patience 3 \
  --des 'HDFTSR-AnomalyDetection' \
  --itr 1
