export CUDA_VISIBLE_DEVICES=0

model_name=DenoisingTimeFormer

# UEA Time Series Classification with DenoisingTimeFormer
# Key idea: Remove noise to extract cleaner discriminative features
python -u run.py \
  --task_name classification \
  --is_training 1 \
  --root_path ./dataset/UEA/ \
  --model_id UEA \
  --model $model_name \
  --data UEA \
  --e_layers 4 \
  --n_heads 8 \
  --d_model 256 \
  --batch_size 16 \
  --learning_rate 0.001 \
  --dropout 0.1 \
  --enable_denoising 1 \
  --denoising_layers 3 \
  --noise_window 20 \
  --denoising_strength 1.0 \
  --feature_enhancement 1 \
  --denoising_loss_weight 0.08 \
  --feature_loss_weight 0.05 \
  --smoothness_loss_weight 0.01 \
  --wavelet_levels 3 \
  --trend_window 32 \
  --seasonal_periods 16 32 64 \
  --use_norm 0 \
  --train_epochs 100 \
  --patience 10 \
  --des 'DenoisingTimeFormer-Classification' \
  --itr 1
