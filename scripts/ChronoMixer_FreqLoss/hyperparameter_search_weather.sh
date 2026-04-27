#!/bin/bash
# Usage: bash scripts/ChronoMixer_FreqLoss/hyperparameter_search_weather.sh [MAX_PARALLEL_JOBS]

PARALLEL_JOBS=${1:-4}
export CUDA_VISIBLE_DEVICES=0

model_name=ChronoMixer
BASE_LOG_DIR="./logs/${model_name}/hyper_search_freq_loss"
mkdir -p $BASE_LOG_DIR

echo "=== Starting Hyperparameter Search for ${model_name} with Freq Loss on Weather ==="

run_search_task() {
    dataset_name=$1
    pred_len=$2
    dm=$3
    nl=$4
    pl=$5
    lr=$6
    bs=$7
    fw=$8
    
    dropout=0.1
    root_path="./dataset/weather/"
    data_path="weather.csv"
    data="custom"
    enc_in=21
    c_out=21

    dataset_log_dir="${BASE_LOG_DIR}/${dataset_name}_${pred_len}"
    mkdir -p "$dataset_log_dir"
    
    log_file="${dataset_log_dir}/dm${dm}_nl${nl}_pl${pl}_lr${lr}_bs${bs}_fw${fw}.log"
    if [ -f "$log_file" ] && grep -q "mse" "$log_file"; then return; fi
    echo ">> Running ${dataset_name} H${pred_len}: DM=${dm} NL=${nl} PL=${pl} LR=${lr} BS=${bs}"

    python -u run.py \
      --task_name long_term_forecast --is_training 1 \
      --root_path $root_path --data_path $data_path \
      --model_id "${dataset_name}_96_${pred_len}_${model_name}_dm${dm}_nl${nl}_pl${pl}_lr${lr}_bs${bs}_freq${fw}" \
      --model $model_name --data $data --features M \
      --seq_len 96 --label_len 48 --pred_len $pred_len \
      --enc_in $enc_in --dec_in $enc_in --c_out $c_out \
      --d_model $dm --num_layers $nl --patch_len $pl \
      --dropout $dropout \
      --learning_rate $lr --batch_size $bs \
      --use_freq_loss --freq_loss_weight $fw \
      --des 'HyperSearch_FreqLoss' --itr 1 \
      > "$log_file" 2>&1
}

export -f run_search_task
export BASE_LOG_DIR model_name

d_models="256 512"
num_layerss="2 3"
patch_lens="8 16 32"
learning_rates="0.001 0.0001 0.00001"
batch_sizes="4 8"
freq_weights="0.1"

job_count=0
dataset="weather"

for pred_len in 96 192 336 720; do
    for dm in $d_models; do
        for nl in $num_layerss; do
            for pl in $patch_lens; do
                for lr in $learning_rates; do
                    for bs in $batch_sizes; do
                        for fw in $freq_weights; do
                            run_search_task $dataset $pred_len $dm $nl $pl $lr $bs $fw &
                            job_count=$((job_count + 1))
                            if [ $((job_count % PARALLEL_JOBS)) -eq 0 ]; then wait; fi
                        done
                    done
                done
            done
        done
    done
done
wait
