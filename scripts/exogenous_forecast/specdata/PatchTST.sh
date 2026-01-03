export CUDA_VISIBLE_DEVICES=0

model_name=PatchTST

python -u run.py \
  --task_name external_regression \
  --is_training 1 \
  --root_path ./dataset/specData/ \
  --model_id specData_PatchTST \
  --model $model_name \
  --data specdata \
  --features S \
  --seq_len 5000 \
  --pred_len 4 \
  --enc_in 1 \
  --c_out 1 \
  --d_model 256 \
  --d_ff 512 \
  --n_heads 4 \
  --e_layers 2 \
  --patch_len 16 \
  --stride 8 \
  --dropout 0.1 \
  --batch_size 32 \
  --train_epochs 20 \
  --patience 5 \
  --learning_rate 0.001 \
  --itr 1 \
  --inverse \
  --des 'specData regression'
