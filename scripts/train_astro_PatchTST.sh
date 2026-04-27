export CUDA_VISIBLE_DEVICES=0

# ==========================================
# PatchTST
# Config based on ETTh1_96_720
# ==========================================
if [ ! -d "./logs/MSTFN_Ablation_GlobalAttn_NoPool" ]; then
    mkdir -p ./logs/MSTFN_Ablation_GlobalAttn_NoPool
fi

echo "Running PatchTST..."
python -u run.py \
  --task_name external_regression \
  --is_training 1 \
  --root_path ./dataset/specData/ \
  --model_id specData_PatchTST_ETTh1Best \
  --model PatchTST \
  --data specdata \
  --features S \
  --seq_len 5000 \
  --pred_len 4 \
  --enc_in 1 \
  --c_out 1 \
  --d_model 128 \
  --d_ff 512 \
  --dropout 0.3 \
  --e_layers 1 \
  --n_heads 16 \
  --factor 3 \
  --patch_len 16 \
  --stride 8 \
  --batch_size 32 \
  --train_epochs 10 \
  --patience 5 \
  --des 'Astro PatchTST' \
  --inverse \
  --itr 1 > logs/MSTFN_Ablation_GlobalAttn_NoPool/Astro_PatchTST.log 2>&1
