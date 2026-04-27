#!/bin/bash
# Baseline 模型超参数敏感性分析：Patch长度 (patch_len)
# 数据集: Weather, 预测长度: 96
# 模型: PatchTST, TimeXer, TimeFilter, D2Vformer (支持patch_len的baseline)

export CUDA_VISIBLE_DEVICES=0

# ====== 数据集配置 ======
root_path="./dataset/weather/"
data_path="weather.csv"
data="custom"
enc_in=21
c_out=21
seq_len=96
pred_len=96

# ====== 待分析的Patch长度 ======
patch_lens="4 8 12 16 24 32"

LOG_DIR="./logs/sensitivity/patch_len"
mkdir -p $LOG_DIR

echo "=== Baseline Models Sensitivity Analysis: patch_len on Weather (pred_len=96) ==="

run_experiment() {
    local model_name=$1
    local patch_len=$2
    local extra_args=$3
    
    log_file="${LOG_DIR}/${model_name}_pl${patch_len}_pred${pred_len}.log"
    
    if [ -f "$log_file" ] && grep -q "mse:" "$log_file" && grep -q "mae:" "$log_file"; then
        echo "[SKIP] ${model_name} patch_len=${patch_len} already completed."
        return
    fi
    
    echo ">> Running ${model_name} patch_len=${patch_len}..."
    
    python -u run.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path $root_path \
      --data_path $data_path \
      --model_id "weather_${seq_len}_${pred_len}_${model_name}_pl${patch_len}" \
      --model $model_name \
      --data $data \
      --features M \
      --seq_len $seq_len \
      --label_len 48 \
      --pred_len $pred_len \
      --enc_in $enc_in \
      --dec_in $enc_in \
      --c_out $c_out \
      --patch_len $patch_len \
      --des 'Sensitivity_PatchLen' \
      --itr 1 \
      $extra_args \
      > "$log_file" 2>&1
    
    echo "[DONE] ${model_name} patch_len=${patch_len}"
}

# ====== PatchTST ======
echo ""
echo "=== PatchTST ==="
for patch_len in $patch_lens; do
    run_experiment "PatchTST" $patch_len \
        "--e_layers 2 --d_layers 1 --factor 3 --n_heads 4 --train_epochs 10"
done

# ====== TimeXer ======
echo ""
echo "=== TimeXer ==="
for patch_len in $patch_lens; do
    run_experiment "TimeXer" $patch_len \
        "--e_layers 1 --factor 3 --d_model 256 --batch_size 4"
done

# ====== TimeFilter ======
echo ""
echo "=== TimeFilter ==="
for patch_len in $patch_lens; do
    run_experiment "TimeFilter" $patch_len \
        "--e_layers 2 --d_layers 1 --d_model 128 --d_ff 256 --dropout 0.3 --learning_rate 0.0005 --batch_size 32"
done

# ====== D2Vformer ======
echo ""
echo "=== D2Vformer ==="
for patch_len in $patch_lens; do
    stride=$((patch_len / 2))
    if [ "$stride" -lt 1 ]; then stride=1; fi
    run_experiment "D2Vformer" $patch_len \
        "--d_model 256 --d_ff 1024 --stride $stride --T2V_outmodel 64 --d2v_alpha 0.2 --dropout 0.05 --learning_rate 0.0005 --batch_size 32 --train_epochs 10 --patience 3 --num_workers 0 --use_gpu False"
done

echo ""
echo "=== Baseline Models Sensitivity (patch_len) Completed ==="
