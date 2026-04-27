import re

def process_full_table(filepath):
    with open(filepath, 'r') as f:
        lines = f.readlines()
        
    counts = [0] * 16 # 8 models * 2 metrics = 16 columns of data
    
    # Mapping columns in the tex file to our counts array
    # Ours: col 1,2 -> counts 0,1
    # TimeFilter: col 3,4 -> counts 2,3
    # ...
    
    # We need to identify data rows. Detailed rows + Avg rows.
    # Data rows usually start with "&" (if dataset name is multirow) or numeric content.
    # Regex to find bold items: \textbf{...}
    
    data_lines = []
    
    # Finding the "1st Count" line index to replace it later
    count_line_idx = -1
    
    for idx, line in enumerate(lines):
        if "1st Count" in line:
            count_line_idx = idx
            continue
            
        # Skip header/footer lines
        if "\\midrule" in line or "\\toprule" in line or "\\bottomrule" in line or "Dataset" in line or "MSE" in line or "cmidrule" in line or "\\begin" in line or "\\end" in line or "\\caption" in line:
            continue
            
        # Crude check for data row: contains "&" and ideally some numbers
        if "&" in line and any(c.isdigit() for c in line):
            data_lines.append(line)

    # Start counting
    for line in data_lines:
        # Split by &
        cells = line.split('&')
        # We expect 1+16+... cells. 
        # Typically the first few cells deal with Dataset/Horizon labels.
        # "Ours" starts at a certain index.
        # Table structure from file content:
        # & 96 & val & val ...
        # OR & Avg. & val & val ...
        
        # Let's clean empty cells from multirow
        # structure: [indent/empty], [Horizon/Avg], [Ours MSE], [Ours MAE], ...
        
        # We need to find where the data starts.
        # Usually it's the last 16 cells.
        if len(cells) < 16:
            continue
            
        # The last 16 cells are the data
        data_cells = cells[-16:]
        
        for i, cell in enumerate(data_cells):
            if "\\textbf" in cell:
                counts[i] += 1
                
    # Format the new count line
    # Schema: \multicolumn{2}{l}{\textbf{1st Count}} & c0 & c1 & ... & c15 \\
    
    new_count_line = "\\multicolumn{2}{l}{\\textbf{1st Count}}"
    for c in counts:
        new_count_line += f" & {c}"
    new_count_line += " \\\\\n"
    
    if count_line_idx != -1:
        lines[count_line_idx] = new_count_line
        
        with open(filepath, 'w') as f:
            f.writelines(lines)
        print("Updated 1st Count line in table.")
        print("New counts:", counts)
    else:
        print("Could not find '1st Count' line to update.")

process_full_table('/home/irving/workspace/TSLib/TNNLS_attn/sections/full_results_table_v1.tex')
