export CUDA_VISIBLE_DEVICES=0

model_name=DenoisingTimeFormer

# PSM Anomaly Detection with DenoisingTimeFormer
# Key idea: Denoise background noise while preserving anomalous patterns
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
  --e_layers 4 \
  --n_heads 8 \
  --enc_in 25 \
  --c_out 25 \
  --d_model 256 \
  --batch_size 128 \
  --learning_rate 0.0005 \
  --dropout 0.1 \
  --anomaly_ratio 1.0 \
  --enable_denoising 1 \
  --denoising_layers 3 \
  --noise_window 16 \
  --denoising_strength 0.7 \
  --feature_enhancement 1 \
  --denoising_loss_weight 0.05 \
  --feature_loss_weight 0.08 \
  --smoothness_loss_weight 0.005 \
  --wavelet_levels 3 \
  --trend_window 20 \
  --seasonal_periods 10 20 50 \
  --use_norm 0 \
  --train_epochs 10 \
  --patience 3 \
  --des 'DenoisingTimeFormer-PSM-AnomalyDetection' \
  --itr 1
