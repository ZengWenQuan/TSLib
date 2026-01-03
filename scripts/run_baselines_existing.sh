#!/bin/bash

# Max parallel jobs
PARALLEL_JOBS=${1:-4}
export CUDA_VISIBLE_DEVICES=0

# Log directory
LOG_DIR="./logs/baseline"
mkdir -p $LOG_DIR

echo "=== Running Existing Baseline Scripts ==="
echo "Parallel jobs: $PARALLEL_JOBS"
echo "Logs will be saved to: $LOG_DIR"

run_script() {
    script_path=$1
    log_name=$2
    
    if [ -f "$script_path" ]; then
        echo "Running $script_path -> ${LOG_DIR}/${log_name}.log"
        # Using bash instead of nohup since we are already inside a script managed by the user
        bash "$script_path" > "${LOG_DIR}/${log_name}.log" 2>&1
        echo "Finished $log_name"
    else
        echo "Warning: Script not found: $script_path"
    fi
}

export -f run_script
export LOG_DIR

job_count=0

# 1. iTransformer (ICLR 2024)
# Note: Assuming script names based on standard conventions or previous grep output
# Using ETTh1 as primary example
run_script "scripts/long_term_forecast/ETT_script/iTransformer_ETTh1.sh" "iTransformer_ETTh1" &
job_count=$((job_count + 1))
[ $((job_count % PARALLEL_JOBS)) -eq 0 ] && wait

# 2. PatchTST (ICLR 2023)
run_script "scripts/long_term_forecast/ETT_script/PatchTST_ETTh1.sh" "PatchTST_ETTh1" &
job_count=$((job_count + 1))
[ $((job_count % PARALLEL_JOBS)) -eq 0 ] && wait

# 3. TimeXer (NeurIPS 2024)
# Note: TimeXer might be under Weather/ECL/ETT based on grep, checking ETT
# If specific ETT script doesn't exist, we might need to use a general one, but assuming standard naming
run_script "scripts/long_term_forecast/ETT_script/TimeXer_ETTh1.sh" "TimeXer_ETTh1" &
job_count=$((job_count + 1))
[ $((job_count % PARALLEL_JOBS)) -eq 0 ] && wait

# 4. DLinear (AAAI 2023)
run_script "scripts/long_term_forecast/ETT_script/DLinear_ETTh1.sh" "DLinear_ETTh1" &
job_count=$((job_count + 1))
[ $((job_count % PARALLEL_JOBS)) -eq 0 ] && wait

# 5. TimesNet (ICLR 2023)
run_script "scripts/long_term_forecast/ETT_script/TimesNet_ETTh1.sh" "TimesNet_ETTh1" &
job_count=$((job_count + 1))
[ $((job_count % PARALLEL_JOBS)) -eq 0 ] && wait

# 6. Autoformer (NeurIPS 2021)
run_script "scripts/long_term_forecast/ETT_script/Autoformer_ETTh1.sh" "Autoformer_ETTh1" &
job_count=$((job_count + 1))
[ $((job_count % PARALLEL_JOBS)) -eq 0 ] && wait

wait
echo "All baseline scripts executed."
