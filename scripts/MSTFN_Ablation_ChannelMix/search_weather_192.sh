#!/bin/bash
# Usage: bash scripts/MSTFN_Ablation_ChannelMix/search_weather_96.sh [MAX_PARALLEL_JOBS] [GPU_ID]

PARALLEL_JOBS=${1:-4}
GPU_ID=${2:-0}
export CUDA_VISIBLE_DEVICES=$GPU_ID

model_name=MSTFN_Ablation_ChannelMix
dataset="weather"
pred_len=192

BASE_LOG_DIR="./logs/${model_name}/hyper_search/${dataset}_${pred_len}"
mkdir -p $BASE_LOG_DIR

echo "=== Starting Hyperparameter Search for ${model_name} on ${dataset} H${pred_len} ==="

run_search_task() {
    dm=$1
    nl=$2
    pl=$3
    lr=$4
    bs=$5
    dropout=0.1
    
    # Dataset details for Weather
    root_path="./dataset/weather/"
    data_path="weather.csv"
    data="custom"
    enc_in=21
    c_out=21

    log_file="${BASE_LOG_DIR}/dm${dm}_nl${nl}_pl${pl}_lr${lr}_bs${bs}.log"
    
    # Skip if log file exists and contains MSE (indicating completion)
    if [ -f "$log_file" ] && grep -q "MSE" "$log_file"; then
       echo "Skipping completed: $log_file"
       return
    fi
    
    echo ">> Running: DM=${dm} NL=${nl} PL=${pl} LR=${lr} BS=${bs}"

    python -u run.py \
      --task_name long_term_forecast --is_training 1 \
      --root_path $root_path --data_path $data_path \
      --model_id "${dataset}_96_${pred_len}_${model_name}_dm${dm}_nl${nl}_pl${pl}_lr${lr}_bs${bs}" \
      --model $model_name --data $data --features M \
      --seq_len 96 --label_len 48 --pred_len $pred_len \
      --enc_in $enc_in --dec_in $enc_in --c_out $c_out \
      --d_model $dm --num_layers $nl --patch_len $pl \
      --dropout $dropout \
      --learning_rate $lr --batch_size $bs \
      --des 'HyperSearch_ChannelMix' --itr 1 \
      > "$log_file" 2>&1
}

export -f run_search_task
export BASE_LOG_DIR model_name dataset pred_len

# Search Space for Weather
d_models="128 256 512" 
num_layerss="2 3"
patch_lens="8 16"
learning_rates="0.001 0.0001"
batch_sizes="16 32"

job_count=0

for dm in $d_models; do
    for nl in $num_layerss; do
        for pl in $patch_lens; do
            for lr in $learning_rates; do
                for bs in $batch_sizes; do
                    run_search_task $dm $nl $pl $lr $bs &
                    
                    job_count=$((job_count + 1))
                    if [ $((job_count % PARALLEL_JOBS)) -eq 0 ]; then
                        wait
                    fi
                done
            done
        done
    done
done

wait
echo "=== Search Completed ==="
