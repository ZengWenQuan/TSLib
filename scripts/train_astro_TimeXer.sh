export CUDA_VISIBLE_DEVICES=0

# ==========================================
# TimeXer
# Config based on ETTh1_96_720 (Long horizon)
# ==========================================
if [ ! -d "./logs/MSTFN_Ablation_GlobalAttn_NoPool" ]; then
    mkdir -p ./logs/MSTFN_Ablation_GlobalAttn_NoPool
fi

echo "Running TimeXer..."
python -u run.py \
  --task_name external_regression \
  --is_training 1 \
  --root_path ./dataset/specData/ \
  --model_id specData_TimeXer_ETTh1Best \
  --model TimeXer \
  --data specdata \
  --features S \
  --seq_len 5000 \
  --pred_len 4 \
  --enc_in 1 \
  --c_out 1 \
  --e_layers 1 \
  --factor 3 \
  --d_model 256 \
  --d_ff 1024 \
  --batch_size 16 \
  --train_epochs 10 \
  --patience 5 \
  --des 'Astro TimeXer' \
  --inverse \
  --itr 1 > logs/MSTFN_Ablation_GlobalAttn_NoPool/Astro_TimeXer.log 2>&1
