#!/bin/bash
# Usage: bash scripts/MSTFN_Ablation_SparseAttn/hyperparameter_search.sh [MAX_PARALLEL_JOBS]

PARALLEL_JOBS=${1:-2}
export CUDA_VISIBLE_DEVICES=0

model_name=MSTFN_Ablation_SparseAttn
BASE_LOG_DIR="./logs/${model_name}/hyper_search"
mkdir -p $BASE_LOG_DIR

echo "=== Starting Hyperparameter Search for ${model_name} ==="
echo "Max parallel jobs: $PARALLEL_JOBS"
echo "Log directory root: $BASE_LOG_DIR"

# Define the run function
run_search_task() {
    dataset_name=$1
    pred_len=$2
    dm=$3
    nl=$4
    pl=$5
    ws=$6
    
    # Fixed params
    lr=0.0001
    bs=8
    dropout=0.1

    # 1. Set Dataset Specific Paths and Params
    case $dataset_name in
        "ETTh1")
            root_path="./dataset/ETT-small/"; data_path="ETTh1.csv"; data="ETTh1"; enc_in=7; c_out=7 ;;
        "ETTh2")
            root_path="./dataset/ETT-small/"; data_path="ETTh2.csv"; data="ETTh2"; enc_in=7; c_out=7 ;;
        "ETTm1")
            root_path="./dataset/ETT-small/"; data_path="ETTm1.csv"; data="ETTm1"; enc_in=7; c_out=7 ;;
        "ETTm2")
            root_path="./dataset/ETT-small/"; data_path="ETTm2.csv"; data="ETTm2"; enc_in=7; c_out=7 ;;
        "weather")
            root_path="./dataset/weather/"; data_path="weather.csv"; data="custom"; enc_in=21; c_out=21 ;;
        *)
            echo "Unknown dataset: $dataset_name"; return ;;
    esac

    # 2. Create Dataset Specific Log Directory
    # Example: logs/MSTFN_Ablation_SparseAttn/hyper_search/ETTh1_96/
    dataset_log_dir="${BASE_LOG_DIR}/${dataset_name}_${pred_len}"
    mkdir -p "$dataset_log_dir"
    
    # 3. Run Training
    # Log filename includes the params being searched
    log_file="${dataset_log_dir}/dm${dm}_nl${nl}_pl${pl}_ws${ws}.log"
    echo ">> Running ${dataset_name} H${pred_len}: DM=${dm} NL=${nl} PL=${pl} WS=${ws}"

    python -u run.py \
      --task_name long_term_forecast --is_training 1 \
      --root_path $root_path --data_path $data_path \
      --model_id ${dataset_name}_96_${pred_len}_${model_name}_dm${dm}_nl${nl}_pl${pl}_ws${ws} \
      --model $model_name --data $data --features M \
      --seq_len 96 --label_len 48 --pred_len $pred_len \
      --enc_in $enc_in --dec_in $enc_in --c_out $c_out \
      --d_model $dm --num_layers $nl --patch_len $pl \
      --window_size $ws \
      --dropout $dropout \
      --learning_rate $lr --batch_size $bs \
      --des 'HyperSearch_SparseAttn' --itr 1 \
      > "$log_file" 2>&1
}

export -f run_search_task
export BASE_LOG_DIR model_name

# Search Space
# d_model: 模型维度
# num_layers: 层数
# patch_len: Patch大小
# window_size: 稀疏注意力窗口大小 (例如 3=左右各1, 5=左右各2)
d_models="256 512"
num_layerss="2 3"
patch_lens="16"
window_sizes="3 5 7"

job_count=0

# Iterate over datasets and prediction lengths
# Datasets: ETTh1 ETTh2 ETTm1 ETTm2 weather
for dataset in ETTh1 ETTh2 ETTm1 ETTm2 weather; do
    for pred_len in 96 192 336 720; do
        for dm in $d_models; do
            for nl in $num_layerss; do
                for pl in $patch_lens; do
                    for ws in $window_sizes; do
                        run_search_task $dataset $pred_len $dm $nl $pl $ws &
                        
                        job_count=$((job_count + 1))
                        if [ $((job_count % PARALLEL_JOBS)) -eq 0 ]; then
                            wait
                        fi
                    done
                done
            done
        done
    done
done

wait
echo "=== All Hyperparameter Search Tasks Completed ==="
