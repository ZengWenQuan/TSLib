#!/bin/bash
# 超参数敏感性分析：回望长度 (seq_len) 对Weather数据集的影响
# 包含 ChronoMixer 和所有 baseline 模型
# 预测长度固定为96

export CUDA_VISIBLE_DEVICES=0

# ====== 数据集配置 ======
root_path="./dataset/weather/"
data_path="weather.csv"
data="custom"
enc_in=21
c_out=21
pred_len=96

# ====== 待分析的回望长度 ======
seq_lens="96 192 336 512 720"

LOG_DIR="./logs/sensitivity/seq_len"
mkdir -p $LOG_DIR

echo "=== Sensitivity Analysis: seq_len on Weather (pred_len=96) ==="
echo "Models: ChronoMixer, PatchTST, iTransformer, TimeXer, D2Vformer"

# ====== 函数：运行单个实验 ======
run_experiment() {
    local model_name=$1
    local seq_len=$2
    local extra_args=$3
    
    log_file="${LOG_DIR}/${model_name}_seq${seq_len}_pred${pred_len}.log"
    
    # 检查是否已完成
    if [ -f "$log_file" ] && grep -q "mse:" "$log_file" && grep -q "mae:" "$log_file"; then
        echo "[SKIP] ${model_name} seq_len=${seq_len} already completed."
        return
    fi
    
    echo ">> Running ${model_name} seq_len=${seq_len}..."
    
    python -u run.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path $root_path \
      --data_path $data_path \
      --model_id "weather_${seq_len}_${pred_len}_sensitivity_${model_name}" \
      --model $model_name \
      --data $data \
      --features M \
      --seq_len $seq_len \
      --label_len $((seq_len / 2)) \
      --pred_len $pred_len \
      --enc_in $enc_in \
      --dec_in $enc_in \
      --c_out $c_out \
      --des 'Sensitivity_SeqLen' \
      --itr 1 \
      $extra_args \
      > "$log_file" 2>&1
    
    echo "[DONE] ${model_name} seq_len=${seq_len}"
}

# ====== ChronoMixer (MSTFN_Ablation_GlobalAttn_NoPool) ======
echo ""
echo "=== ChronoMixer ==="
for seq_len in $seq_lens; do
    run_experiment "MSTFN_Ablation_GlobalAttn_NoPool" $seq_len \
        "--d_model 64 --num_layers 3 --patch_len 8 --dropout 0.1 --learning_rate 0.001 --batch_size 4"
done

# ====== PatchTST ======
echo ""
echo "=== PatchTST ==="
for seq_len in $seq_lens; do
    run_experiment "PatchTST" $seq_len \
        "--e_layers 2 --d_layers 1 --factor 3 --n_heads 4 --train_epochs 10"
done

# ====== iTransformer ======
echo ""
echo "=== iTransformer ==="
for seq_len in $seq_lens; do
    run_experiment "iTransformer" $seq_len \
        "--e_layers 3 --d_layers 1 --factor 3 --d_model 512 --d_ff 512"
done

# ====== TimeXer ======
echo ""
echo "=== TimeXer ==="
for seq_len in $seq_lens; do
    run_experiment "TimeXer" $seq_len \
        "--e_layers 1 --factor 3 --d_model 256 --batch_size 4"
done

# ====== D2Vformer ======
echo ""
echo "=== D2Vformer ==="
for seq_len in $seq_lens; do
    run_experiment "D2Vformer" $seq_len \
        "--d_model 256 --d_ff 1024 --patch_len 8 --stride 4 --T2V_outmodel 64 --d2v_alpha 0.2 --dropout 0.05 --learning_rate 0.0005 --batch_size 32 --train_epochs 10 --patience 3 --num_workers 0 --use_gpu False"
done

echo ""
echo "=== All Sensitivity Analysis (seq_len) Completed ==="
echo "Logs saved in: $LOG_DIR"
