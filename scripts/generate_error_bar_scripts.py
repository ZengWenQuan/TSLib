import os
import shutil

# Base directory for the new scripts
base_dir = "/home/irving/workspace/TSLib/scripts/error_bar_experiment"

# Datasets configuration
datasets = {
    "ETTh1": {"data": "ETTh1", "root_path": "./dataset/ETT-small/", "data_path": "ETTh1.csv", "enc_in": 7},
    "ETTh2": {"data": "ETTh2", "root_path": "./dataset/ETT-small/", "data_path": "ETTh2.csv", "enc_in": 7},
    "ETTm1": {"data": "ETTm1", "root_path": "./dataset/ETT-small/", "data_path": "ETTm1.csv", "enc_in": 7},
    "ETTm2": {"data": "ETTm2", "root_path": "./dataset/ETT-small/", "data_path": "ETTm2.csv", "enc_in": 7},
    "Weather": {"data": "custom", "root_path": "./dataset/weather/", "data_path": "weather.csv", "enc_in": 21},
    "Traffic": {"data": "custom", "root_path": "./dataset/traffic/", "data_path": "traffic.csv", "enc_in": 862},
    "Electricity": {"data": "custom", "root_path": "./dataset/electricity/", "data_path": "electricity.csv", "enc_in": 321},
}

# Models to include
models = ["ChronoMixer", "PatchTST", "iTransformer", "TimeMixer", "TimeXer", "TimesNet", "DLinear"]

# Prediction lengths
pred_lens = [96, 192, 336, 720]
seq_len = 96

# Seeds for error bars - running 3 seeds
seeds = [2021, 2022, 2023] 

def get_model_params(model_name, dataset_name):
    """
    Returns the OFFICIAL parameters (or best practices) for each model.
    Note: 'label_len' is handled separately in the main loop for TimeMixer.
    """
    common = "--des 'Exp'"
    
    if model_name == "ChronoMixer":
        # Our proposed model: SOTA config
        return f"{common} --e_layers 2 --d_layers 1 --factor 3 --d_model 128 --d_ff 256 --batch_size 32"
    
    elif model_name == "TimeMixer":
        # Official ETT script: d_model 16, d_ff 32, batch_size 128, LR 0.01, down_sampling
        # IMPORTANT: TimeMixer requires down_sampling parameters to function correctly.
        return f"{common} --e_layers 2 --d_model 16 --d_ff 32 --batch_size 128 --learning_rate 0.01 --down_sampling_layers 3 --down_sampling_method avg --down_sampling_window 2 --patience 10"
    
    elif model_name == "PatchTST":
        # Official ETT script: e_layers 1 (surprisingly), n_heads 16 (commented best), d_model 128, d_ff 256, patch_len 16, stride 8
        # We use a robust config often cited in papers for fairness: e_layers 3, n_heads 16, batch 128
        return f"{common} --e_layers 3 --n_heads 16 --d_model 128 --d_ff 256 --batch_size 128 --patch_len 16 --stride 8"
        
    elif model_name == "iTransformer":
        # Official ETT script: e_layers 2, d_model 128, d_ff 128
        return f"{common} --e_layers 2 --d_model 128 --d_ff 128 --batch_size 32"
        
    elif model_name == "TimeXer":
         # TimeXer settings (similar to PatchTST usually)
         return f"{common} --e_layers 2 --d_model 128 --d_ff 256 --batch_size 32 --patch_len 16 --stride 8"

    elif model_name == "TimesNet":
        # Official ETT script: e_layers 2, d_model 16, d_ff 32, top_k 5
        return f"{common} --e_layers 2 --d_model 16 --d_ff 32 --top_k 5 --batch_size 32"

    elif model_name == "DLinear":
        # Official script: defaults
        return f"{common} --e_layers 2 --d_model 128 --d_ff 256 --batch_size 32"

    else:
        return f"{common} --e_layers 2 --d_model 128 --d_ff 256 --batch_size 32"

# Clean up existing implementation directories to force regeneration
# CAREFUL: Do not delete run_queue.sh
if os.path.exists(base_dir):
    for item in os.listdir(base_dir):
        item_path = os.path.join(base_dir, item)
        if os.path.isdir(item_path):
            shutil.rmtree(item_path)
            print(f"Removed old directory: {item_path}")
else:
    os.makedirs(base_dir)

# Special check for run_queue.sh existence, if not remake it? 
# No, let's assume user has it or we will regenerate it if asked.
# Actually, let's be safe and regenerate run_queue.sh too in this script to be self-contained.
run_queue_path = os.path.join(base_dir, "run_queue.sh")
with open(run_queue_path, "w") as f:
    f.write("""#!/bin/bash

# 获取脚本所在目录
BASE_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# 并行任务数，默认为2
PARALLEL_NUM=${1:-2}

# 获取项目根目录 (假设此脚本位于 scripts/error_bar_experiment/ 下)
PROJECT_ROOT="$( cd "$BASE_DIR/../../" && pwd )"
echo "项目根目录: $PROJECT_ROOT"

# 切换到项目根目录，确保 run.py 和相对路径正确
cd "$PROJECT_ROOT"

echo "正在扫描 $BASE_DIR 下子文件夹中的所有 .sh 脚本..."

# 查找所有子目录下的 .sh 文件
find "$BASE_DIR" -mindepth 2 -name "*.sh" > task_queue.txt

TOTAL_TASKS=$(wc -l < task_queue.txt)

if [ "$TOTAL_TASKS" -eq 0 ]; then
    echo "未找到任何脚本任务！"
    exit 1
fi

echo "共发现 $TOTAL_TASKS 个任务脚本。"
echo "开始并行执行，并发数: $PARALLEL_NUM"

# 使用 xargs 进行并行调度
cat task_queue.txt | xargs -n 1 -P "$PARALLEL_NUM" -I {} bash -c "echo '[开始] {}'; bash '{}'; echo '[完成] {}'"

echo "所有任务执行完毕。"
rm task_queue.txt
""")
os.chmod(run_queue_path, 0o755)
print("Regenerated run_queue.sh")


# Main generation loop
for dataset_name, config in datasets.items():
    dataset_dir = os.path.join(base_dir, dataset_name)
    if not os.path.exists(dataset_dir):
        os.makedirs(dataset_dir)
    
    # List to hold all commands for this dataset's commands.txt
    all_dataset_commands = []

    # Create a script for each model
    for model in models:
        script_content = ""
        
        # Special handling for TimeMixer label_len (Official is 0, we used 48)
        # Using 0 as per official script
        current_label_len = 0 if model == "TimeMixer" else 48
         
        # Loop over prediction lengths
        # Note: Official scripts iterate pred_len inside the script. We do the same.
        for pl in pred_lens:
            # Loop over seeds for error bars
            for seed in seeds: 
                model_id = f"{dataset_name}_{seq_len}_{pl}_s{seed}"
                
                # Log path relative to the root
                log_dir = f"./logs/error_bar_experiment/{dataset_name}"
                log_name = f"{model}_{seq_len}_{pl}_s{seed}.log"
                log_file = os.path.join(log_dir, log_name)
                
                # Careful constructing the command
                # Note: config['enc_in'] is used for enc_in, dec_in, c_out
                cmd = f"""
if [ ! -d "{log_dir}" ]; then
  mkdir -p {log_dir}
fi

python -u run.py \\
  --task_name long_term_forecast \\
  --is_training 1 \\
  --root_path {config['root_path']} \\
  --data_path {config['data_path']} \\
  --model_id {model_id} \\
  --model {model} \\
  --data {config['data']} \\
  --features M \\
  --seq_len {seq_len} \\
  --label_len {current_label_len} \\
  --pred_len {pl} \\
  --enc_in {config['enc_in']} \\
  --dec_in {config['enc_in']} \\
  --c_out {config['enc_in']} \\
  {get_model_params(model, dataset_name)} \\
  --seed {seed} \\
  --itr 1 > {log_file} 2>&1

"""
                script_content += cmd
                
                # Single line command for commands.txt (stripping newlines from cmd string roughly)
                # We need a clean single line command
                single_cmd = f"python -u run.py --task_name long_term_forecast --is_training 1 --root_path {config['root_path']} --data_path {config['data_path']} --model_id {model_id} --model {model} --data {config['data']} --features M --seq_len {seq_len} --label_len {current_label_len} --pred_len {pl} --enc_in {config['enc_in']} --dec_in {config['enc_in']} --c_out {config['enc_in']} {get_model_params(model, dataset_name)} --seed {seed} --itr 1 > {log_file} 2>&1"
                
                # Ensure log dir creation is handled. In run_queue.sh we create logs beforehand? 
                # Or we can chain it: "mkdir -p ... && python ..."
                full_single_cmd = f"mkdir -p {log_dir} && {single_cmd}"
                all_dataset_commands.append(full_single_cmd)
        
        # Write to model .sh file
        script_path = os.path.join(dataset_dir, f"{model}.sh")
        with open(script_path, "w") as f:
            f.write(script_content)
            
    # Write consolidated commands.txt
    commands_txt_path = os.path.join(dataset_dir, "commands.txt")
    with open(commands_txt_path, "w") as f:
        for cmd in all_dataset_commands:
            f.write(cmd + "\n")
        
    print(f"Generated scripts and commands.txt for {dataset_name}")

print(f"All scripts generated in {base_dir}")
