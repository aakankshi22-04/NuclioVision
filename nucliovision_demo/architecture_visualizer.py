# demo/architecture_visualizer.py
# Architecture visualization tools for NuclioVision demo

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from matplotlib.patches import FancyBboxPatch

def visualize_nucliovision_architecture():
    """Create a visual representation of the NuclioVision architecture"""
    fig, ax = plt.subplots(1, 1, figsize=(16, 10))
    
    # Define colors for different components
    colors = {
        'input': '#E8F4FD',
        'vit': '#FFE5B4',
        'decoder': '#C8E6C9',
        'output': '#FFCDD2'
    }
    
    # Input patch
    input_box = FancyBboxPatch((1, 7), 2, 1.5, 
                               boxstyle="round,pad=0.1", 
                               facecolor=colors['input'], 
                               edgecolor='black', linewidth=2)
    ax.add_patch(input_box)
    ax.text(2, 7.75, 'Input Patch\n1024×1024×3', ha='center', va='center', fontsize=10, weight='bold')
    
    # Vision Transformer Encoder
    vit_box = FancyBboxPatch((5, 6), 3, 3, 
                             boxstyle="round,pad=0.1", 
                             facecolor=colors['vit'], 
                             edgecolor='black', linewidth=2)
    ax.add_patch(vit_box)
    ax.text(6.5, 7.5, 'Vision Transformer\nEncoder (SAM-H)', ha='center', va='center', fontsize=12, weight='bold')
    
    # Add attention visualization inside ViT
    for i in range(3):
        att_box = patches.Rectangle((5.2 + i*0.8, 6.2), 0.6, 0.6, 
                                   facecolor='lightblue', edgecolor='navy', linewidth=1)
        ax.add_patch(att_box)
        ax.text(5.5 + i*0.8, 6.5, f'H{i+1}', ha='center', va='center', fontsize=8)
    
    # U-Net Decoder stages
    decoder_stages = [
        {'pos': (10, 8), 'size': (2, 1), 'label': 'Decoder\nStage 1'},
        {'pos': (10, 6.5), 'size': (2, 1), 'label': 'Decoder\nStage 2'},
        {'pos': (10, 5), 'size': (2, 1), 'label': 'Decoder\nStage 3'},
        {'pos': (10, 3.5), 'size': (2, 1), 'label': 'Decoder\nStage 4'}
    ]
    
    for stage in decoder_stages:
        decoder_box = FancyBboxPatch(stage['pos'], stage['size'][0], stage['size'][1],
                                    boxstyle="round,pad=0.05", 
                                    facecolor=colors['decoder'], 
                                    edgecolor='black', linewidth=1)
        ax.add_patch(decoder_box)
        ax.text(stage['pos'][0] + stage['size'][0]/2, stage['pos'][1] + stage['size'][1]/2, 
                stage['label'], ha='center', va='center', fontsize=9)
    
    # Output heads
    class_box = FancyBboxPatch((14, 7), 2, 1, 
                               boxstyle="round,pad=0.1", 
                               facecolor=colors['output'], 
                               edgecolor='black', linewidth=2)
    ax.add_patch(class_box)
    ax.text(15, 7.5, 'Classification\nHead', ha='center', va='center', fontsize=10, weight='bold')
    
    inst_box = FancyBboxPatch((14, 5), 2, 1, 
                              boxstyle="round,pad=0.1", 
                              facecolor=colors['output'], 
                              edgecolor='black', linewidth=2)
    ax.add_patch(inst_box)
    ax.text(15, 5.5, 'Instance\nHead', ha='center', va='center', fontsize=10, weight='bold')
    
    # Add arrows
    arrows = [
        ((3, 7.75), (5, 7.5)),  # Input to ViT
        ((8, 7.5), (10, 7.5)),  # ViT to Decoder
        ((12, 7.5), (14, 7.5)), # Decoder to Classification
        ((12, 5.75), (14, 5.5)) # Decoder to Instance
    ]
    
    for start, end in arrows:
        ax.annotate('', xy=end, xytext=start,
                   arrowprops=dict(arrowstyle='->', lw=2, color='black'))
    
    # Add title and labels
    ax.set_title('NuclioVision Architecture: U-Net with Vision Transformer Encoder', 
                fontsize=16, weight='bold', pad=20)
    
    # Add legend
    legend_elements = [
        patches.Patch(color=colors['input'], label='Input Layer'),
        patches.Patch(color=colors['vit'], label='Vision Transformer'),
        patches.Patch(color=colors['decoder'], label='U-Net Decoder'),
        patches.Patch(color=colors['output'], label='Output Heads')
    ]
    ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(0.98, 0.98))
    
    # Set limits and remove axes
    ax.set_xlim(0, 17)
    ax.set_ylim(2, 10)
    ax.set_aspect('equal')
    ax.axis('off')
    
    plt.tight_layout()
    plt.show()

def visualize_attention_mechanism():
    """Visualize the attention mechanism in Vision Transformer"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Create dummy attention maps
    patch_size = 32
    attention_maps = np.random.rand(6, patch_size, patch_size)
    
    for i, ax in enumerate(axes.flat):
        im = ax.imshow(attention_maps[i], cmap='viridis', interpolation='nearest')
        ax.set_title(f'Attention Head {i+1}', fontsize=12, weight='bold')
        ax.set_xticks([])
        ax.set_yticks([])
        
        # Add colorbar
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    plt.suptitle('Vision Transformer Attention Maps\n(Multi-Head Self-Attention)', 
                fontsize=16, weight='bold')
    plt.tight_layout()
    plt.show()

def compare_architectures():
    """Compare NuclioVision with traditional U-Net"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
    
    # Traditional U-Net
    ax1.set_title('Traditional U-Net', fontsize=14, weight='bold')
    
    # Encoder path
    for i in range(4):
        y_pos = 6 - i * 1.5
        box = FancyBboxPatch((1, y_pos), 2, 1, 
                            boxstyle="round,pad=0.05", 
                            facecolor='lightblue', 
                            edgecolor='black')
        ax1.add_patch(box)
        ax1.text(2, y_pos + 0.5, f'Conv Block\n{2**(6+i)} filters', 
                ha='center', va='center', fontsize=9)
    
    # Decoder path
    for i in range(4):
        y_pos = 1.5 + i * 1.5
        box = FancyBboxPatch((5, y_pos), 2, 1, 
                            boxstyle="round,pad=0.05", 
                            facecolor='lightgreen', 
                            edgecolor='black')
        ax1.add_patch(box)
        ax1.text(6, y_pos + 0.5, f'UpConv Block\n{2**(9-i)} filters', 
                ha='center', va='center', fontsize=9)
    
    ax1.set_xlim(0, 8)
    ax1.set_ylim(0, 8)
    ax1.axis('off')
    
    # NuclioVision
    ax2.set_title('NuclioVision (ViT + U-Net)', fontsize=14, weight='bold')
    
    # Input
    input_box = FancyBboxPatch((1, 6), 1.5, 1, 
                              boxstyle="round,pad=0.05", 
                              facecolor='#E8F4FD', 
                              edgecolor='black')
    ax2.add_patch(input_box)
    ax2.text(1.75, 6.5, 'Input', ha='center', va='center', fontsize=10)
    
    # ViT Encoder
    vit_box = FancyBboxPatch((3.5, 5), 2, 3, 
                            boxstyle="round,pad=0.1", 
                            facecolor='#FFE5B4', 
                            edgecolor='black', linewidth=2)
    ax2.add_patch(vit_box)
    ax2.text(4.5, 6.5, 'Vision\nTransformer\nEncoder', ha='center', va='center', fontsize=10, weight='bold')
    
    # U-Net Decoder
    for i in range(3):
        y_pos = 2 + i * 1.5
        box = FancyBboxPatch((6.5, y_pos), 1.5, 1, 
                            boxstyle="round,pad=0.05", 
                            facecolor='#C8E6C9', 
                            edgecolor='black')
        ax2.add_patch(box)
        ax2.text(7.25, y_pos + 0.5, f'Decoder\nStage {i+1}', 
                ha='center', va='center', fontsize=9)
    
    ax2.set_xlim(0, 9)
    ax2.set_ylim(0, 8)
    ax2.axis('off')
    
    plt.tight_layout()
    plt.show()