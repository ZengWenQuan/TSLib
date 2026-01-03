#!/bin/bash

# Max parallel jobs
PARALLEL_JOBS=${1:-4}
export CUDA_VISIBLE_DEVICES=0

# Log directory
LOG_DIR="./logs/baseline"
mkdir -p $LOG_DIR

echo "=== Running ALL Baseline Scripts ==="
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

# List of target models to run
# Note: MSTFN is our model, excluded from baseline run
MODELS="iTransformer PatchTST TimeXer DLinear TimesNet Autoformer"

# Find and run scripts for each model in all dataset directories
# Using find to locate scripts that match the model name
# Typical patterns: ModelName_Dataset.sh or ModelName.sh inside dataset folder

for model in $MODELS; do
    echo "--- Scheduling tasks for $model ---"
    
    # Find scripts that contain the model name in filename
    # Exclude files with "MSTFN" just in case
    # This might catch e.g. "iTransformer_ETTh1.sh", "iTransformer.sh"
    
    find scripts/long_term_forecast -name "*${model}*.sh" | grep -v "MSTFN" | sort | while read script_path; do
        
        # Construct a log name based on file path
        # e.g., scripts/long_term_forecast/ETT_script/iTransformer_ETTh1.sh -> ETT_script_iTransformer_ETTh1
        # Removing the prefix "scripts/long_term_forecast/" and extension ".sh"
        
        base_name=$(basename "$script_path" .sh)
        dir_name=$(dirname "$script_path")
        parent_dir=$(basename "$dir_name")
        
        log_name="${parent_dir}_${base_name}"
        
        run_script "$script_path" "$log_name" &
        
        # Parallel control
        job_count=$((job_count + 1))
        # Note: variable scope in while loop might be tricky, but job_count update here is local to subprocess if piped.
        # However, for this simple dispatch script, we can just sleep a bit or use a counter file if needed.
        # A simpler way without while loop pipe issues is to iterate over a list.
        
    done
done

# Since the while loop above runs in a subshell, job_count won't update correctly for the `wait` logic in the main shell.
# Re-implementing with a flat list approach to handle job control correctly.

echo "--- Re-scanning and executing with proper job control ---"

# Get list of all scripts
SCRIPT_LIST=$(find scripts/long_term_forecast -name "*.sh" | grep -E "iTransformer|PatchTST|TimeXer|DLinear|TimesNet|Autoformer" | grep -v "MSTFN" | sort)

count=0
for script_path in $SCRIPT_LIST; do
    base_name=$(basename "$script_path" .sh)
    dir_name=$(dirname "$script_path")
    parent_dir=$(basename "$dir_name")
    log_name="${parent_dir}_${base_name}"
    
    run_script "$script_path" "$log_name" &
    
    count=$((count + 1))
    if [ $((count % PARALLEL_JOBS)) -eq 0 ]; then
        wait
    fi
done

wait
echo "All baseline scripts executed."
