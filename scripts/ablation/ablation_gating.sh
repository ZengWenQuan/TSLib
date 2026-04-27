#!/bin/bash
# Usage: bash scripts/ablation_gating.sh [MAX_PARALLEL_JOBS]
# Ablation Study: Scalar Gating vs Vector Gating
# Datasets: ETTh1, ETTh2, ETTm1, ETTm2, Weather
# Pred Lens: 96, 192, 336, 720

PARALLEL_JOBS=${1:-2}
export CUDA_VISIBLE_DEVICES=0

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT_DIR" || exit 1

BASE_LOG_DIR="$ROOT_DIR/logs/ablation"
mkdir -p $BASE_LOG_DIR

echo "=== Starting Ablation Study: Scalar vs Vector Gating ==="
echo "Max parallel jobs: $PARALLEL_JOBS"
echo "Log directory root: $BASE_LOG_DIR"

# Define the run function
run_ablation_task() {
    model_name=$1
    log_subdir=$2
    dataset_name=$3
    pred_len=$4
    root_path=$5
    data_path=$6
    data_type=$7
    dm=$8
    nl=$9
    pl=${10}
    lr=${11}
    bs=${12}
    enc_in=${13}

    dropout=0.1
    
    # Create Log Directory
    dataset_log_dir="${BASE_LOG_DIR}/${log_subdir}"
    mkdir -p "$dataset_log_dir"
    
    log_file="${dataset_log_dir}/${dataset_name}_pred${pred_len}.log"
    
    # Skip if already finished
    if [ -f "$log_file" ] && grep -q "mse" "$log_file" && grep -q "mae" "$log_file"; then
        echo ">> Skip: $log_file already exists and finished."
        return
    fi
    
    echo ">> Running ${model_name} on ${dataset_name} PredLen=${pred_len}: DM=${dm} NL=${nl} PL=${pl} LR=${lr} BS=${bs}"

    python -u "$ROOT_DIR/run.py" \
      --task_name long_term_forecast --is_training 1 \
      --root_path $root_path --data_path $data_path \
      --model_id "${dataset_name}_96_${pred_len}_${model_name}" \
      --model $model_name --data $data_type --features M \
      --seq_len 96 --label_len 48 --pred_len $pred_len \
      --enc_in $enc_in --dec_in $enc_in --c_out $enc_in \
      --d_model $dm --num_layers $nl --patch_len $pl \
      --dropout $dropout \
      --learning_rate $lr --batch_size $bs \
      --des 'Ablation_Gating' --itr 1 --train_epochs 10 --patience 3 \
      > "$log_file" 2>&1
}

export -f run_ablation_task
export BASE_LOG_DIR
export ROOT_DIR

# Dataset Configurations: dataset_name, pred_len, root_path, data_path, data_type, dm, nl, pl, lr, bs, enc_in
# Based on Appendix Table in 8_appendix_b_hyperparams.tex
declare -a CONFIGS=(
    # ETTh1
    "ETTh1 96 $ROOT_DIR/dataset/ETT-small/ ETTh1.csv ETTh1 64 3 32 0.0001 8 7"
    "ETTh1 192 $ROOT_DIR/dataset/ETT-small/ ETTh1.csv ETTh1 128 2 8 0.0001 8 7"
    "ETTh1 336 $ROOT_DIR/dataset/ETT-small/ ETTh1.csv ETTh1 32 2 8 0.001 4 7"
    "ETTh1 720 $ROOT_DIR/dataset/ETT-small/ ETTh1.csv ETTh1 32 2 8 0.001 8 7"
    # ETTh2
    "ETTh2 96 $ROOT_DIR/dataset/ETT-small/ ETTh2.csv ETTh2 128 2 32 0.0001 4 7"
    "ETTh2 192 $ROOT_DIR/dataset/ETT-small/ ETTh2.csv ETTh2 64 2 32 0.0001 4 7"
    "ETTh2 336 $ROOT_DIR/dataset/ETT-small/ ETTh2.csv ETTh2 128 2 32 0.001 4 7"
    "ETTh2 720 $ROOT_DIR/dataset/ETT-small/ ETTh2.csv ETTh2 64 4 8 0.0001 4 7"
    # ETTm1
    "ETTm1 96 $ROOT_DIR/dataset/ETT-small/ ETTm1.csv ETTm1 256 2 8 0.001 8 7"
    "ETTm1 192 $ROOT_DIR/dataset/ETT-small/ ETTm1.csv ETTm1 256 2 9 0.0001 4 7"
    "ETTm1 336 $ROOT_DIR/dataset/ETT-small/ ETTm1.csv ETTm1 128 3 8 0.001 8 7"
    "ETTm1 720 $ROOT_DIR/dataset/ETT-small/ ETTm1.csv ETTm1 32 3 8 0.001 4 7"
    # ETTm2
    "ETTm2 96 $ROOT_DIR/dataset/ETT-small/ ETTm2.csv ETTm2 64 3 32 0.001 8 7"
    "ETTm2 192 $ROOT_DIR/dataset/ETT-small/ ETTm2.csv ETTm2 32 4 16 0.001 4 7"
    "ETTm2 336 $ROOT_DIR/dataset/ETT-small/ ETTm2.csv ETTm2 256 2 16 0.001 8 7"
    "ETTm2 720 $ROOT_DIR/dataset/ETT-small/ ETTm2.csv ETTm2 256 2 16 0.001 8 7"
    # Weather
    "weather 96 $ROOT_DIR/dataset/weather/ weather.csv custom 64 3 8 0.001 4 21"
    "weather 192 $ROOT_DIR/dataset/weather/ weather.csv custom 64 3 8 0.001 4 21"
    "weather 336 $ROOT_DIR/dataset/weather/ weather.csv custom 32 3 8 0.001 4 21"
    "weather 720 $ROOT_DIR/dataset/weather/ weather.csv custom 64 3 8 0.001 8 21"
)

MODELS=("ChronoMixer ChronoMixer_ScalarGate" "ChronoMixer_VectorGate ChronoMixer_VectorGate")

job_count=0

for model_pair in "${MODELS[@]}"; do
    read -r model_name log_subdir <<< "$model_pair"
    echo "--- Processing Model: $model_name -> $log_subdir ---"
    
    for cfg in "${CONFIGS[@]}"; do
        read -r dataset_name pred_len root_path data_path data_type dm nl pl lr bs enc_in <<< "$cfg"
        
        run_ablation_task $model_name $log_subdir $dataset_name $pred_len $root_path $data_path $data_type $dm $nl $pl $lr $bs $enc_in &
        
        job_count=$((job_count + 1))
        if [ $((job_count % PARALLEL_JOBS)) -eq 0 ]; then
            wait
        fi
    done
done

wait
echo "=== Ablation Study Completed (${#CONFIGS[@]} configs x 2 models = $((${#CONFIGS[@]} * 2)) tasks) ==="
