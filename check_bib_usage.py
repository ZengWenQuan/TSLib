
import glob
import re

# Get all keys from bib file
with open('TNNLS_attn/refs.bib', 'r') as f:
    bib_content = f.read()
    keys = re.findall(r'@\w+\{([^,]+),', bib_content)

# Get all tex content
tex_content = ""
for filepath in glob.glob('TNNLS_attn/**/*.tex', recursive=True):
    with open(filepath, 'r') as f:
        tex_content += f.read()

# Check usage
unused_keys = []
for key in keys:
    if key not in tex_content:
        unused_keys.append(key)

print("Unused Keys:")
for key in unused_keys:
    print(key)
