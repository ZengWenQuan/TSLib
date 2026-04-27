export CUDA_VISIBLE_DEVICES=0

model_name=TimeKAN

if [ ! -d "./logs/MSTFN_Ablation_GlobalAttn_NoPool" ]; then
    mkdir -p ./logs/MSTFN_Ablation_GlobalAttn_NoPool
fi

echo "Running TimeKAN..."
python -u run.py \
  --task_name external_regression \
  --is_training 1 \
  --root_path ./dataset/specData/ \
  --model_id specData_TimeKAN_ETTh1Best \
  --model $model_name \
  --data specdata \
  --features S \
  --seq_len 5000 \
  --label_len 0 \
  --pred_len 4 \
  --enc_in 1 \
  --c_out 1 \
  --d_model 16 \
  --d_ff 32 \
  --e_layers 2 \
  --down_sampling_layers 3 \
  --down_sampling_window 2 \
  --begin_order 1 \
  --dropout 0.1 \
  --batch_size 8 \
  --train_epochs 10 \
  --patience 5 \
  --learning_rate 0.01 \
  --des 'Astro TimeKAN' \
  --inverse \
  --itr 1 > logs/MSTFN_Ablation_GlobalAttn_NoPool/Astro_TimeKAN.log 2>&1
