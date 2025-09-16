import torch
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

def create_nuclei_colormap():
    """Create a colormap for different nuclei types"""
    # This is a simplified version - in a real implementation, this would match the PanNuke dataset colors
    nuclei_colors = [
        [0, 0, 0],        # Background
        [255, 0, 0],      # Neoplastic cells
        [0, 255, 0],      # Inflammatory
        [0, 0, 255],      # Connective
        [255, 255, 0],    # Dead
        [255, 0, 255]     # Epithelial
    ]
    return ListedColormap(nuclei_colors)

def visualize_attention_maps(model, input_tensor):
    """Visualize attention maps from ViT encoder"""
    # This is a placeholder for the actual attention map visualization
    # In a real implementation, this would access the attention maps from the ViT encoder
    
    # Create dummy attention maps
    batch_size, num_heads, seq_len, _ = 1, 3, 64, 64  # Example dimensions
    
    # Create random attention maps for visualization
    attention_maps = torch.rand(batch_size, num_heads, seq_len, seq_len)
    
    # Visualize first 3 attention heads
    plt.figure(figsize=(15, 5))
    for i in range(3):
        plt.subplot(1, 3, i+1)
        plt.imshow(attention_maps[0, i].cpu().numpy())
        plt.title(f'Attention Head {i+1}')
        plt.colorbar()
    plt.suptitle('Dummy Attention Maps Visualization')
    plt.show()

def visualize_segmentation_result(input_patch, segmentation_mask):
    """Visualize input patch and segmentation result side-by-side"""
    import matplotlib.pyplot as plt
    
    # Convert tensors to numpy arrays
    input_patch = input_patch.squeeze().permute(1, 2, 0).cpu().numpy()
    
    # Handle both raw output and already processed masks
    if len(segmentation_mask.shape) == 4:
        # Raw model output
        segmentation_mask = segmentation_mask.argmax(dim=1)
    
    segmentation_mask = segmentation_mask.squeeze().cpu().numpy()
    
    # Create visualization
    plt.figure(figsize=(12, 6))
    
    # Input image
    plt.subplot(1, 2, 1)
    plt.imshow(input_patch)
    plt.title('Input Patch')
    plt.axis('off')
    
    # Segmentation result
    plt.subplot(1, 2, 2)
    plt.imshow(segmentation_mask, cmap=create_nuclei_colormap(), interpolation='none')
    plt.title('Segmentation Result')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()