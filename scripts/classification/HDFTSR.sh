export CUDA_VISIBLE_DEVICES=0

model_name=HDFTSR

python -u run.py \
  --task_name classification \
  --is_training 1 \
  --root_path ./dataset/UEA/ \
  --model_id UEA \
  --model $model_name \
  --data UEA \
  --e_layers 3 \
  --d_model 256 \
  --batch_size 16 \
  --learning_rate 0.001 \
  --dropout 0.1 \
  --use_freq 1 \
  --use_local_attn 1 \
  --local_window 32 \
  --use_norm 0 \
  --train_epochs 100 \
  --patience 10 \
  --des 'HDFTSR-Classification' \
  --itr 1
