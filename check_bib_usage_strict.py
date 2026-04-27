
import re
import os

# 1. Get List of Active Files from main.tex
active_files = ['TNNLS_attn/main.tex']
base_dir = 'TNNLS_attn'

with open('TNNLS_attn/main.tex', 'r') as f:
    for line in f:
        match = re.search(r'\\input\{([^}]+)\}', line)
        if match:
            filename = match.group(1)
            # Remove comments
            if not line.strip().startswith('%'):
                 active_files.append(os.path.join(base_dir, filename))

# 2. Get all keys from bib file
with open('TNNLS_attn/refs.bib', 'r') as f:
    bib_content = f.read()
    keys = re.findall(r'@\w+\{([^,]+),', bib_content)

# 3. Scan only active files
tex_content = ""
for filepath in active_files:
    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            tex_content += f.read()
    else:
        print(f"Warning: File {filepath} not found.")

# 4. Check usage
unused_keys = []
for key in keys:
    if key not in tex_content:
        unused_keys.append(key)

print("Real Unused Keys in Active Files:")
for key in unused_keys:
    print(key)
