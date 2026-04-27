import re

def parse_latex_table_line(line):
    # Split by &, but ignore \&
    # Return list of cells
    return [cell.strip() for cell in line.split('&')]

def clean_value(val_str):
    # Remove latex formatting like \textbf{}, \underline{}, etc.
    if not val_str:
        return None
    
    # Remove wrappers
    val = re.sub(r'\\textbf\{([^}]+)\}', r'\1', val_str)
    val = re.sub(r'\\underline\{([^}]+)\}', r'\1', val)
    # Remove dollar signs or other math wrappers if any (unlikely in this table but safe)
    val = val.replace('$', '')
    
    try:
        return float(val)
    except ValueError:
        return None

def format_value(val, is_best, is_second):
    s = f"{val:.3f}"
    if is_best:
        return f"\\textbf{{{s}}}"
    elif is_second:
        return f"\\underline{{{s}}}"
    else:
        return s

def process_file(filepath):
    with open(filepath, 'r') as f:
        lines = f.readlines()

    new_lines = []
    # State machine
    in_tabular = False
    
    # Define columns to compare. 
    # Structure of reordered_table_avg_v1.tex:
    # Col 0: Dataset Name
    # Col 1-2: Ours (MSE, MAE)
    # Col 3-4: TimeFilter
    # Col 5-6: TimeMixer
    # Col 7-8: TimeXer
    # Col 9-10: iTransformer
    # Col 11-12: PatchTST
    # Col 13-14: TimesNet
    # Col 15-16: DLinear
    
    # Metrics are pairs: (MSE, MAE). So we compare (1, 3, 5, 7, 9, 11, 13, 15) and (2, 4, 6, 8, 10, 12, 14, 16)
    mse_indices = [1, 3, 5, 7, 9, 11, 13, 15]
    mae_indices = [2, 4, 6, 8, 10, 12, 14, 16]

    dataset_rows_start = False

    for line in lines:
        if "\\begin{tabular}" in line:
            in_tabular = True
            new_lines.append(line)
            continue
        if "\\end{tabular}" in line:
            in_tabular = False
            new_lines.append(line)
            continue
            
        if not in_tabular:
            new_lines.append(line)
            continue
            
        # Inside tabular
        # Check if it's a data row
        # Skip header rows (midrule, multirow, etc)
        if "\\midrule" in line or "\\toprule" in line or "\\bottomrule" in line or "Dataset" in line or "MSE" in line or "cmidrule" in line:
            new_lines.append(line)
            continue

        # This should be a data row (e.g., "ETTh1 & ...")
        # Split cells
        cells = line.split('&')
        if len(cells) < 17: # Not enough columns
            new_lines.append(line)
            continue

        # Extract values
        row_values = []
        original_cells = []
        
        # Last cell might have \\ at the end
        last_cell = cells[-1].strip()
        line_ending = ""
        if "\\\\" in last_cell:
            line_ending = " \\\\"
            last_cell = last_cell.replace("\\\\", "").strip()
        cells[-1] = last_cell

        # Parse
        numeric_values = [clean_value(c) for c in cells] # Index 0 is label (ETTh1), will be None

        # Compare MSE
        mse_vals = []
        for idx in mse_indices:
            v = numeric_values[idx]
            if v is not None:
                mse_vals.append((v, idx))
        
        # Sort MSE (lower is better)
        mse_vals.sort(key=lambda x: x[0])
        best_mse_idx = mse_vals[0][1] if mse_vals else -1
        second_mse_idx = mse_vals[1][1] if len(mse_vals) > 1 else -1

        # Compare MAE
        mae_vals = []
        for idx in mae_indices:
            v = numeric_values[idx]
            if v is not None:
                mae_vals.append((v, idx))
        
        mae_vals.sort(key=lambda x: x[0])
        best_mae_idx = mae_vals[0][1] if mae_vals else -1
        second_mae_idx = mae_vals[1][1] if len(mae_vals) > 1 else -1

        # Reconstruct line
        new_cells = [cells[0]] # Dataset label
        
        for i in range(1, len(cells)):
            val = numeric_values[i]
            if val is None:
                new_cells.append(cells[i]) # Keep original text if not parsed
                continue
                
            is_best = (i == best_mse_idx) or (i == best_mae_idx)
            is_second = (i == second_mse_idx) or (i == second_mae_idx)
            
            # Special logic: Tie handling?
            # If multiple values equal best, all bold? Yes.
            # If multiple equal second, all underline? Yes.
            
            # Tie-breaking logic: Column priority (Leftmost gets the prize)
            # Find the index of the absolute first best/second match
            
            # Re-evaluate who is strictly best/second based on index
            
            # Find exact first best index
            strict_best_idx = -1
            best_val = mse_vals[0][0] if i in mse_indices else mae_vals[0][0]
            
            # Look for the first column that has this value
            relevant_indices = mse_indices if i in mse_indices else mae_indices
            for col_idx in relevant_indices:
                if numeric_values[col_idx] == best_val:
                    strict_best_idx = col_idx
                    break
            
            # Find exact first second best index
            strict_second_idx = -1
            if (i in mse_indices and len(mse_vals) > 1) or (i in mae_indices and len(mae_vals) > 1):
                second_val = mse_vals[1][0] if i in mse_indices else mae_vals[1][0]
                # If second value equals first value (duplicate bests), skip it or treat as second?
                # User said: "don't appear side by side" -> implies unique rank.
                # If val1 == val2, then col1 is best, col2 is second.
                
                # Let's rebuild the sorted list STABLEY based on (value, index)
                # numeric_values contains allvals
                # Filter relevant ones
                pairs = []
                for col_idx in relevant_indices:
                    v = numeric_values[col_idx]
                    if v is not None:
                        pairs.append((v, col_idx))
                
                # Sort by value ASC, then by index ASC
                pairs.sort(key=lambda x: (x[0], x[1]))
                
                if len(pairs) > 0: strict_best_idx = pairs[0][1]
                if len(pairs) > 1: strict_second_idx = pairs[1][1]

            is_best = (i == strict_best_idx)
            is_second = (i == strict_second_idx)

            formatted = format_value(val, is_best, is_second)
            new_cells.append(formatted)

        # Join line
        new_line = " & ".join(new_cells) + line_ending + "\n"
        new_lines.append(new_line)

    # Write back
    with open(filepath, 'w') as f:
        f.writelines(new_lines)
    print(f"Updated highlights in {filepath}")

# Execute
process_file('/home/irving/workspace/TSLib/TNNLS_attn/sections/reordered_table_avg_v1.tex')
