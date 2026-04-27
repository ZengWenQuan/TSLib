
import os
import re
import pandas as pd

log_dir = '/home/irving/workspace/TSLib/logs/attn_ablation'
results = []

# Pattern: Dataset_Variant_Horizon.log
filename_pattern = re.compile(r'([A-Za-z0-9]+)_([A-Za-z0-9]+)_(\d+)\.log')
metrics_pattern = re.compile(r'mse:(\d+\.\d+), mae:(\d+\.\d+)')

files = os.listdir(log_dir)
for file in files:
    if not file.endswith('.log'):
        continue
    
    match_name = filename_pattern.match(file)
    if not match_name:
        continue
    
    dataset, variant, horizon = match_name.groups()
    horizon = int(horizon)
    
    with open(os.path.join(log_dir, file), 'r') as f:
        content = f.read()
        matches = metrics_pattern.findall(content)
        if matches:
            mse, mae = matches[-1]
            results.append({
                'Dataset': dataset,
                'Variant': variant,
                'Metrics': 'MSE',
                'Value': float(mse)
            })
            results.append({
                'Dataset': dataset,
                'Variant': variant,
                'Metrics': 'MAE',
                'Value': float(mae)
            })

df = pd.DataFrame(results)

# Calculate Average across horizons
avg_df = df.groupby(['Dataset', 'Variant', 'Metrics'])['Value'].mean().reset_index()

# Pivot for display
table = avg_df.pivot_table(index=['Variant'], columns=['Dataset', 'Metrics'], values='Value')

# Main Results (Reference from Paper)
# ETTh1: MSE 0.434, MAE 0.436
# Weather: MSE 0.250, MAE 0.276
main_results = {
    ('ETTh1', 'MSE'): 0.434,
    ('ETTh1', 'MAE'): 0.436,
    ('Weather', 'MSE'): 0.250,
    ('Weather', 'MAE'): 0.276
}

print("\\begin{table}[!t]")
print("\\centering")
print("\\caption{Ablation study on ETTh1 and Weather datasets. We report the average MSE and MAE over all prediction lengths ($T \\in \{96, 192, 336, 720\}$). The best results are highlighted in bold.}")
print("\\label{tab:ablation_avg}")
print("\\begin{tabular}{l|cc|cc}")
print("\\toprule")
print("\\multirow{2}{*}{\\textbf{Model Variant}} & \\multicolumn{2}{c|}{\\textbf{ETTh1}} & \\multicolumn{2}{c}{\\textbf{Weather}} \\\\")
print("\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}")
print(" & \\textbf{MSE} & \\textbf{MAE} & \\textbf{MSE} & \\textbf{MAE} \\\\")
print("\\midrule")

# Row 1: Full Model (Ours)
row_str = "ChronoMixer (Full)"
vals = []
for dataset in ['ETTh1', 'Weather']:
    for metric in ['MSE', 'MAE']:
        val = main_results.get((dataset, metric), 0)
        vals.append(val)
        
# Determine best values for bolding (Manual logic for simplicity here, or compare)
# ETTh1 Best: Full (0.434) vs others
# Weather Best: ChannelMix (0.246) vs Full (0.250) vs others
best_etth1_mse = 0.434
best_etth1_mae = 0.436
# We need to peek at calculated values to determine 'best' dynamically? 
# Let's just print first, user can check bolding or I can calculate it.
# To be safe, I'll print the computed table to stdout first to see values.

datasets = ['ETTh1', 'Weather']
metrics = ['MSE', 'MAE']

# Helper to format
def fmt(val, is_best=False):
    s = f"{val:.3f}"
    return f"\\textbf{{{s}}}" if is_best else s

# Re-organize data for easy access
data_map = {} # (Dataset, Variant, Metric) -> val
for _, row in avg_df.iterrows():
    data_map[(row['Dataset'], row['Variant'], row['Metrics'])] = row['Value']

# Add Main to data_map as 'Full'
for k, v in main_results.items():
    data_map[(k[0], 'Full', k[1])] = v

# Define Rows order
variants_order = ['Full', 'NoGlobal', 'NoLocal', 'NoGate', 'ChannelMix']
display_names = {
    'Full': 'ChronoMixer (Full)',
    'NoGlobal': 'w/o Global',
    'NoLocal': 'w/o Local',
    'NoGate': 'w/o Gating',
    'ChannelMix': 'w/ Channel Mixing'
}

# Values for finding min
dat_vals = {} # (Dataset, Metric) -> [val1, val2...]
for d in datasets:
    for m in metrics:
        vals = []
        for v in variants_order:
            if v == 'Full':
                val = main_results.get((d, m))
            else:
                val = data_map.get((d, v, m))
            if val is not None:
                vals.append(val)
        dat_vals[(d, m)] = vals

for var_key in variants_order:
    line = [display_names[var_key]]
    for d in datasets:
        for m in metrics:
            if var_key == 'Full':
                val = main_results.get((d, m))
            else:
                val = data_map.get((d, var_key, m))
            
            if val is None:
                line.append("-")
            else:
                is_best = (val == min(dat_vals[(d, m)]))
                line.append(fmt(val, is_best))
    print(" & ".join(line) + " \\\\")

print("\\bottomrule")
print("\\end{tabular}")
print("\\end{table}")
