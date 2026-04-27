export CUDA_VISIBLE_DEVICES=0

model_name=ChronoMixer

if [ ! -d "./logs/MSTFN_Ablation_GlobalAttn_NoPool" ]; then
    mkdir -p ./logs/MSTFN_Ablation_GlobalAttn_NoPool
fi

python -u run.py \
  --task_name external_regression \
  --is_training 1 \
  --root_path ./dataset/specData/ \
  --model_id specData_ChronoMixer_Astro_ETTh1Best \
  --model $model_name \
  --data specdata \
  --features S \
  --seq_len 5000 \
  --pred_len 4 \
  --enc_in 1 \
  --c_out 1 \
  --d_model 64 \
  --d_ff 256 \
  --n_heads 4 \
  --e_layers 3 \
  --patch_len 32 \
  --dropout 0.1 \
  --batch_size 8 \
  --train_epochs 10 \
  --patience 5 \
  --learning_rate 0.0001 \
  --itr 1 \
  --inverse \
  --des 'Astro regression task using ETTh1 best hypers' > logs/MSTFN_Ablation_GlobalAttn_NoPool/Astro_ChronoMixer_ETTh1Best.log 2>&1
