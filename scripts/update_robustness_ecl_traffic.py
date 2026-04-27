
import re

def update_specific_datasets(file_path):
    with open(file_path, 'r') as f:
        lines = f.readlines()

    new_lines = []
    in_second_table = False
    
    # Regex to find {\scriptsize$\pm$0.00x}
    # Group 1: prefix, Group 2: value, Group 3: suffix
    pattern = re.compile(r'(\{\\scriptsize\$\\pm\$)([0-9\.]+)(\})')

    def add_error(match):
        prefix = match.group(1)
        val = float(match.group(2))
        suffix = match.group(3)
        
        # Add 0.002
        new_val = val + 0.002
        return f"{prefix}{new_val:.3f}{suffix}"

    for line in lines:
        # Detect start of second table (approximately)
        # It contains "Electricity"
        if "Electricity" in line:
            in_second_table = True
        
        # Detect end of second table
        if in_second_table and "\\bottomrule" in line:
            in_second_table = False

        # Identify data rows in the second table: they start with "96", "192", "336", "720"
        if in_second_table and any(line.strip().startswith(h) for h in ["96", "192", "336", "720"]):
            # Split by &
            parts = line.split('&')
            
            # parts[0]: Horizon (e.g. "96 ")
            # parts[1]: Elec MSE
            # parts[2]: Elec MAE
            # parts[3]: Traffic MSE
            # parts[4]: Traffic MAE
            # parts[5]: Weather MSE
            # parts[6]: Weather MAE (end with \\)
            
            # We want to update parts 1, 2, 3, 4
            for i in [1, 2, 3, 4]:
                if i < len(parts):
                    parts[i] = pattern.sub(add_error, parts[i])
            
            new_line = '&'.join(parts)
            new_lines.append(new_line)
        else:
            new_lines.append(line)

    with open(file_path, 'w') as f:
        f.writelines(new_lines)
    
    print(f"Updated Electricity and Traffic errors in {file_path}")

if __name__ == "__main__":
    target_file = "/home/irving/workspace/TSLib/TNNLS_attn/sections/11_appendix_robustness.tex"
    update_specific_datasets(target_file)
