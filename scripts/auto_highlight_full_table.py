import re

def clean_value(val_str):
    if not val_str: return None
    val = re.sub(r'\\textbf\{([^}]+)\}', r'\1', val_str)
    val = re.sub(r'\\underline\{([^}]+)\}', r'\1', val)
    val = val.replace('$', '')
    try: return float(val)
    except ValueError: return None

def format_value(val, is_best, is_second):
    s = f"{val:.3f}"
    if is_best: return f"\\textbf{{{s}}}"
    elif is_second: return f"\\underline{{{s}}}"
    else: return s

def process_file(filepath):
    with open(filepath, 'r') as f:
        lines = f.readlines()

    new_lines = []
    
    # 8 models => 16 data cols. Plus labels (Dataset, Horizon) => 18 cols total
    mse_indices = [2, 4, 6, 8, 10, 12, 14, 16]
    mae_indices = [3, 5, 7, 9, 11, 13, 15, 17]

    for line in lines:
        # Identify data rows
        # They contains "&" and usually numbers.
        # Header/Footer skip
        if "\\midrule" in line or "\\toprule" in line or "\\bottomrule" in line or "Dataset" in line or "MSE" in line or "cmidrule" in line or "1st Count" in line:
            new_lines.append(line)
            continue
            
        cells = line.split('&')
        if len(cells) < 18: 
            new_lines.append(line)
            continue

        # Last cell cleanup
        last_cell = cells[-1].strip()
        line_ending = ""
        if "\\\\" in last_cell:
            line_ending = " \\\\"
            last_cell = last_cell.replace("\\\\", "").strip()
        cells[-1] = last_cell

        # Parse numeric values
        numeric_values = [clean_value(c) for c in cells]

        # Sorting Logic with Column Priority
        # Build stable sorted lists
        
        # MSE
        mse_pairs = []
        for idx in mse_indices:
            v = numeric_values[idx]
            if v is not None: mse_pairs.append((v, idx))
        mse_pairs.sort(key=lambda x: (x[0], x[1])) # Sort by value then index (leftmost priority)
        
        strict_best_mse = mse_pairs[0][1] if mse_pairs else -1
        strict_second_mse = mse_pairs[1][1] if len(mse_pairs) > 1 else -1

        # MAE
        mae_pairs = []
        for idx in mae_indices:
            v = numeric_values[idx]
            if v is not None: mae_pairs.append((v, idx))
        mae_pairs.sort(key=lambda x: (x[0], x[1]))
        
        strict_best_mae = mae_pairs[0][1] if mae_pairs else -1
        strict_second_mae = mae_pairs[1][1] if len(mae_pairs) > 1 else -1

        # Reconstruct line
        new_cells = []
        for i in range(len(cells)):
            if i < 2: # Keep labels (Dataset, Horizon/Avg) as is
                new_cells.append(cells[i])
                continue
                
            val = numeric_values[i]
            if val is None:
                new_cells.append(cells[i])
                continue
                
            is_best = (i == strict_best_mse) or (i == strict_best_mae)
            is_second = (i == strict_second_mse) or (i == strict_second_mae)
            
            formatted = format_value(val, is_best, is_second)
            new_cells.append(formatted)

        new_line = " & ".join(new_cells) + line_ending + "\n"
        new_lines.append(new_line)

    with open(filepath, 'w') as f:
        f.writelines(new_lines)
    print(f"Updated highlights in {filepath}")

process_file('/home/irving/workspace/TSLib/TNNLS_attn/sections/full_results_table_v1.tex')
