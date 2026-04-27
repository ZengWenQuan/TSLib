
import os
import re
import pandas as pd

log_dir = '/home/irving/workspace/TSLib/logs/attn_ablation'
results = []

# Pattern to parse filename: Dataset_Variant_Horizon.log
# Example: Weather_ChannelMix_96.log
filename_pattern = re.compile(r'([A-Za-z0-9]+)_([A-Za-z0-9]+)_(\d+)\.log')

# Pattern to parse metrics: mse:0.1605..., mae:0.2138...
metrics_pattern = re.compile(r'mse:(\d+\.\d+), mae:(\d+\.\d+)')

files = os.listdir(log_dir)
for file in files:
    if not file.endswith('.log'):
        continue
    
    match_name = filename_pattern.match(file)
    if not match_name:
        print(f"Skipping file with unexpected name format: {file}")
        continue
    
    dataset, variant, horizon = match_name.groups()
    horizon = int(horizon)
    
    file_path = os.path.join(log_dir, file)
    with open(file_path, 'r') as f:
        content = f.read()
        # Find all matches, take the last one as it's the final test result
        matches = metrics_pattern.findall(content)
        if matches:
            mse, mae = matches[-1]
            results.append({
                'Dataset': dataset,
                'Variant': variant,
                'Horizon': horizon,
                'MSE': float(mse),
                'MAE': float(mae)
            })
        else:
            print(f"No metrics found in {file}")

df = pd.DataFrame(results)
if df.empty:
    print("No results found.")
else:
    # Sort for better readability
    df = df.sort_values(by=['Dataset', 'Variant', 'Horizon'])
    print(df.to_string(index=False))
    
    # Also print a pivot table style for easier LaTeX construction
    pivot_mse = df.pivot(index=['Dataset', 'Variant'], columns='Horizon', values='MSE')
    pivot_mae = df.pivot(index=['Dataset', 'Variant'], columns='Horizon', values='MAE')
    
    print("\n--- MSE Table ---")
    print(pivot_mse.to_string())
    print("\n--- MAE Table ---")
    print(pivot_mae.to_string())

    print("\n--- LaTeX Table Body (Weather) ---")
    mse_fmt = "{:.3f}"
    mae_fmt = "{:.3f}"
    
    # Filter for Weather
    df_w = df[df['Dataset'] == 'Weather']
    variants = ['ChannelMix', 'NoGate', 'NoGlobal', 'NoLocal'] # Define order
    
    for var in variants:
        row = df_w[df_w['Variant'] == var]
        if row.empty: continue
        
        # Calculate Avg
        avg_mse = row['MSE'].mean()
        avg_mae = row['MAE'].mean()
        
        # Get individual values
        mses = [row[row['Horizon']==h]['MSE'].values[0] for h in [96, 192, 336, 720]]
        maes = [row[row['Horizon']==h]['MAE'].values[0] for h in [96, 192, 336, 720]]
        
        # Format
        line = f"{var} & "
        line += " & ".join([mse_fmt.format(x) for x in mses]) + " & "
        line += " & ".join([mae_fmt.format(x) for x in maes]) + " & "
        line += f"{mse_fmt.format(avg_mse)} & {mae_fmt.format(avg_mae)} \\\\"
        print(line)

