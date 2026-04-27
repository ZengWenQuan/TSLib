
import graphviz
import os

def generate_chronomixer_diagram():
    # Define colors closer to the reference image
    COLOR_BLUE = "#DAE8FC"     # Local branch
    COLOR_BLUE_BORDER = "#6C8EBF"
    
    COLOR_ORANGE = "#FFE6CC"   # Gate/Global/FFN
    COLOR_ORANGE_BORDER = "#D79B00"
    
    COLOR_GREEN = "#D5E8D4"    # AddNorm
    COLOR_GREEN_BORDER = "#82B366"
    
    COLOR_GREY = "#F5F5F5"     # Background/Clusters
    
    dot = graphviz.Digraph('ChronoMixer', comment='ChronoMixer Architecture', format='png')
    
    # Graph attributes for aesthetics
    dot.attr(rankdir='TB', splines='ortho', nodesep='0.6', ranksep='0.5')
    dot.attr('node', shape='rect', style='filled,rounded', fontname='Helvetica', penwidth='1.5')
    dot.attr('edge', fontname='Helvetica', fontsize='10')

    # --- INPUT ---
    dot.node('Input', 'Input Token\n[B, N, D]', shape='plaintext', style='')

    # --- 3 BRANCHES ---
    # We use a subgraph to keep them parallel
    
    # 1. Local Branch
    with dot.subgraph(name='cluster_local') as c:
        c.attr(style='invis')
        c.node('DWConv', 'DWConv\n(Depthwise)', fillcolor=COLOR_BLUE, color=COLOR_BLUE_BORDER)
        c.node('PWConv', 'PWConv\n(Pointwise)', fillcolor=COLOR_BLUE, color=COLOR_BLUE_BORDER)
        c.edge('DWConv', 'PWConv')

    # 2. Gate Branch
    with dot.subgraph(name='cluster_gate') as c:
        c.attr(style='invis')
        c.node('ContextGate', 'Context Gate\n(Proj + Pool + MLP)', fillcolor=COLOR_ORANGE, color=COLOR_ORANGE_BORDER)
        # Sigmoid node
        c.node('Sigmoid', 'σ', shape='circle', fixedsize='true', width='0.4', fillcolor='white', color='black')
        c.edge('ContextGate', 'Sigmoid')

    # 3. Global Branch
    with dot.subgraph(name='cluster_global') as c:
        c.attr(style='invis')
        c.node('GlobalAttn', 'Global Attention\n(Self-Attn)', fillcolor=COLOR_ORANGE, color=COLOR_ORANGE_BORDER)

    # Connections from Input
    dot.edge('Input', 'DWConv', label='local')
    dot.edge('Input', 'ContextGate', label='gate')
    dot.edge('Input', 'GlobalAttn', label='global')

    # --- FUSION Operations ---
    # Multiplication nodes
    dot.node('Mul1', '⊙', shape='circle', fixedsize='true', width='0.4', fillcolor='white')
    dot.node('Mul2', '⊙', shape='circle', fixedsize='true', width='0.4', fillcolor='white')
    
    # Addition Node
    dot.node('Add1', '⊕', shape='circle', fixedsize='true', width='0.4', fillcolor='white')

    # Wiring Fusion
    # Local * g
    dot.edge('PWConv', 'Mul1')
    dot.edge('Sigmoid', 'Mul1', label='g')
    
    # Global * (1-g)
    dot.edge('GlobalAttn', 'Mul2')
    dot.edge('Sigmoid', 'Mul2', label='1-g')
    
    # Sum
    dot.edge('Mul1', 'Add1')
    dot.edge('Mul2', 'Add1')

    # --- POST PROCESSING ---
    dot.node('AddNorm1', 'Add & Norm', fillcolor=COLOR_GREEN, color=COLOR_GREEN_BORDER)
    dot.node('FFN', 'FFN', fillcolor=COLOR_ORANGE, color=COLOR_ORANGE_BORDER)
    dot.node('AddNorm2', 'Add & Norm', fillcolor=COLOR_GREEN, color=COLOR_GREEN_BORDER)

    dot.edge('Add1', 'AddNorm1')
    
    # Residual 1 (Input -> AddNorm1)
    # Using constraint=false to avoid messing up layout, style=dashed
    dot.edge('Input', 'AddNorm1', style='dashed', constraint='false', color='gray')

    dot.edge('AddNorm1', 'FFN')
    dot.edge('FFN', 'AddNorm2')
    
    # Residual 2 (AddNorm1 -> AddNorm2)
    dot.edge('AddNorm1', 'AddNorm2', style='dashed', constraint='false', color='gray')

    # --- OUTPUT ---
    dot.node('Output', 'Output\n[B, N, D]', shape='plaintext', style='')
    dot.edge('AddNorm2', 'Output')

    # Save
    output_path = 'chronomixer_arch'
    dot.render(output_path, view=False)
    print(f"Diagram generated at {os.path.abspath(output_path + '.png')}")

if __name__ == "__main__":
    generate_chronomixer_diagram()
