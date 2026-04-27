#!/bin/bash
# Usage: bash scripts/MSTFN_LGD_VarHead/hyperparameter_search_lr_bs.sh [MAX_PARALLEL_JOBS]
# Example: bash scripts/MSTFN_LGD_VarHead/hyperparameter_search_lr_bs.sh 4

PARALLEL_JOBS=${1:-2}
export CUDA_VISIBLE_DEVICES=0

model_name=MSTFN_LGD_VarHead
BASE_LOG_DIR="./logs/${model_name}/lr_bs_search"
mkdir -p $BASE_LOG_DIR

echo "=== Starting LR & BS Hyperparameter Search ==="
echo "Max parallel jobs: $PARALLEL_JOBS"
echo "Log directory root: $BASE_LOG_DIR"

# Define the run function
run_search_task() {
    dataset_name=$1
    pred_len=$2
    lr=$3
    bs=$4
    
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
        "traffic")
            root_path="./dataset/traffic/"; data_path="traffic.csv"; data="custom"; enc_in=862; c_out=862 ;;
        "weather")
            root_path="./dataset/weather/"; data_path="weather.csv"; data="custom"; enc_in=21; c_out=21 ;;
        "ELC")
            # Assuming 'ELC' means Electricity
            root_path="./dataset/electricity/"; data_path="electricity.csv"; data="custom"; enc_in=321; c_out=321 ;;
        *)
            echo "Unknown dataset: $dataset_name"; return ;;
    esac

    # 2. Set Model Hyperparameters (Based on hyper.txt)
    # Default values
    d_model=512; num_layers=2; patch_len=16; dropout=0.1

    if [ "$dataset_name" == "ETTh1" ]; then
        if [ "$pred_len" == "96" ]; then d_model=256; num_layers=3; patch_len=24; dropout=0.1;
        elif [ "$pred_len" == "192" ]; then d_model=256; num_layers=2; patch_len=24; dropout=0.1;
        elif [ "$pred_len" == "336" ]; then d_model=512; num_layers=4; patch_len=24; dropout=0.15;
        elif [ "$pred_len" == "720" ]; then d_model=256; num_layers=4; patch_len=32; dropout=0.1; fi
    elif [ "$dataset_name" == "ETTh2" ]; then
        if [ "$pred_len" == "96" ]; then d_model=1024; num_layers=2; patch_len=8; dropout=0.1;
        elif [ "$pred_len" == "192" ]; then d_model=128; num_layers=2; patch_len=24; dropout=0.1;
        elif [ "$pred_len" == "336" ]; then d_model=128; num_layers=2; patch_len=24; dropout=0.1;
        elif [ "$pred_len" == "720" ]; then d_model=128; num_layers=3; patch_len=8; dropout=0.1; fi
    elif [ "$dataset_name" == "ETTm1" ]; then
        if [ "$pred_len" == "96" ]; then d_model=512; num_layers=3; patch_len=24; dropout=0.1;
        elif [ "$pred_len" == "192" ]; then d_model=512; num_layers=3; patch_len=8; dropout=0.1;
        elif [ "$pred_len" == "336" ]; then d_model=512; num_layers=2; patch_len=8; dropout=0.1;
        elif [ "$pred_len" == "720" ]; then d_model=256; num_layers=2; patch_len=8; dropout=0.1; fi
    elif [ "$dataset_name" == "ETTm2" ]; then
        if [ "$pred_len" == "96" ]; then d_model=1024; num_layers=3; patch_len=8; dropout=0.1;
        elif [ "$pred_len" == "192" ]; then d_model=1024; num_layers=2; patch_len=16; dropout=0.1;
        elif [ "$pred_len" == "336" ]; then d_model=256; num_layers=3; patch_len=16; dropout=0.1;
        elif [ "$pred_len" == "720" ]; then d_model=512; num_layers=2; patch_len=8; dropout=0.1; fi
    elif [ "$dataset_name" == "traffic" ]; then
        # Assumed dropout=0.1 for 96 instead of 16
        if [ "$pred_len" == "96" ]; then d_model=1024; num_layers=3; patch_len=8; dropout=0.1;
        elif [ "$pred_len" == "192" ]; then d_model=1024; num_layers=3; patch_len=24; dropout=0.1;
        elif [ "$pred_len" == "336" ]; then d_model=1024; num_layers=3; patch_len=24; dropout=0.1;
        elif [ "$pred_len" == "720" ]; then d_model=1024; num_layers=3; patch_len=24; dropout=0.1; fi
    elif [ "$dataset_name" == "weather" ]; then
        if [ "$pred_len" == "96" ]; then d_model=1024; num_layers=3; patch_len=8; dropout=0.1;
        elif [ "$pred_len" == "192" ]; then d_model=1024; num_layers=2; patch_len=16; dropout=0.1;
        elif [ "$pred_len" == "336" ]; then d_model=256; num_layers=3; patch_len=24; dropout=0.1;
        elif [ "$pred_len" == "720" ]; then d_model=512; num_layers=2; patch_len=8; dropout=0.1; fi
    elif [ "$dataset_name" == "ELC" ]; then
        if [ "$pred_len" == "96" ]; then d_model=512; num_layers=3; patch_len=8; dropout=0.1;
        elif [ "$pred_len" == "192" ]; then d_model=512; num_layers=3; patch_len=16; dropout=0.1;
        elif [ "$pred_len" == "336" ]; then d_model=512; num_layers=2; patch_len=16; dropout=0.1;
        elif [ "$pred_len" == "720" ]; then d_model=512; num_layers=3; patch_len=8; dropout=0.1; fi
    fi

    # 3. Create Dataset Specific Log Directory
    # Example: logs/MSTFN_LGD_VarHead/lr_bs_search/ETTh1_96/
    dataset_log_dir="${BASE_LOG_DIR}/${dataset_name}_${pred_len}"
    mkdir -p "$dataset_log_dir"
    
    # 4. Run Training
    log_file="${dataset_log_dir}/lr_${lr}_bs_${bs}.log"
    echo ">> Running ${dataset_name} H${pred_len}: LR=${lr} BS=${bs} (dm=${d_model}, nl=${num_layers}, pl=${patch_len})"

    python -u run.py \
      --task_name long_term_forecast --is_training 1 \
      --root_path $root_path --data_path $data_path \
      --model_id ${dataset_name}_96_${pred_len}_${model_name} \
      --model $model_name --data $data --features M \
      --seq_len 96 --label_len 48 --pred_len $pred_len \
      --enc_in $enc_in --dec_in $enc_in --c_out $c_out \
      --d_model $d_model --num_layers $num_layers --patch_len $patch_len \
      --dropout $dropout \
      --learning_rate $lr --batch_size $bs \
      --des 'HyperSearch_LR_BS' --itr 1 \
      > "$log_file" 2>&1
}

export -f run_search_task
export BASE_LOG_DIR model_name

# Search Space
# LR coefficients: 1 2.5 5 7.5
# Orders of magnitude: 1e-4, 1e-3 (Can expand if needed)
lrs="0.0001 0.00025 0.0005 0.00075 0.001 0.0025 0.005 0.0075"
bss="4 8 16"

job_count=0

# Iterate over all datasets and prediction lengths
# Datasets: ETTh1 ETTh2 ETTm1 ETTm2 traffic weather ELC
for dataset in ETTh1 ETTh2 ETTm1 ETTm2 traffic weather ELC; do
    for pred_len in 96 192 336 720; do
        for lr in $lrs; do
            for bs in $bss; do
                run_search_task $dataset $pred_len $lr $bs &
                
                job_count=$((job_count + 1))
                if [ $((job_count % PARALLEL_JOBS)) -eq 0 ]; then
                    wait
                fi
            done
        done
    done
done

wait
echo "=== All Hyperparameter Search Tasks Completed ==="
