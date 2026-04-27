export CUDA_VISIBLE_DEVICES=0

# ==========================================
# DLinear
# Config based on ETTh1
# ==========================================
if [ ! -d "./logs/MSTFN_Ablation_GlobalAttn_NoPool" ]; then
    mkdir -p ./logs/MSTFN_Ablation_GlobalAttn_NoPool
fi

echo "Running DLinear..."
python -u run.py \
  --task_name external_regression \
  --is_training 1 \
  --root_path ./dataset/specData/ \
  --model_id specData_DLinear_ETTh1Best \
  --model DLinear \
  --data specdata \
  --features S \
  --seq_len 5000 \
  --pred_len 4 \
  --enc_in 1 \
  --c_out 1 \
  --e_layers 2 \
  --batch_size 32 \
  --train_epochs 10 \
  --patience 5 \
  --des 'Astro DLinear' \
  --inverse \
  --itr 1 > logs/MSTFN_Ablation_GlobalAttn_NoPool/Astro_DLinear.log 2>&1
