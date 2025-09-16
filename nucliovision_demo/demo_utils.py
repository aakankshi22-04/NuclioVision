# demo/utils.py
# Utility functions for NuclioVision demo

import cv2
import numpy as np
import torch
import yaml
import os

def load_config(config_path="config.yaml"):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def load_patch(patch_path):
    """Load and preprocess input patch"""
    # Load image
    patch = cv2.imread(patch_path)
    
    # Basic preprocessing
    patch = cv2.resize(patch, (1024, 1024))  # Resize to model input size
    patch = patch / 255.0                   # Normalize to [0, 1]
    patch = torch.FloatTensor(patch).permute(2, 0, 1).unsqueeze(0)  # Convert to tensor
    
    return patch

def save_result(result, output_path):
    """Save segmentation result"""
    # Convert tensor to numpy array
    result = result.squeeze().cpu().numpy()
    
    # Convert to visualization format
    result_vis = np.argmax(result, axis=0).astype(np.uint8)
    
    # Save as PNG
    cv2.imwrite(output_path, result_vis)

def visualize_result(input_patch, result):
    """Visualize input and segmentation result side-by-side"""
    import matplotlib.pyplot as plt
    
    # Convert tensors to numpy arrays
    input_patch = input_patch.squeeze().permute(1, 2, 0).cpu().numpy()
    result = result.squeeze().cpu().numpy()
    
    # Create visualization
    plt.figure(figsize=(12, 6))
    
    # Input image
    plt.subplot(1, 2, 1)
    plt.imshow(input_patch)
    plt.title('Input Patch')
    plt.axis('off')
    
    # Segmentation result
    plt.subplot(1, 2, 2)
    plt.imshow(result, cmap='viridis')
    plt.title('Segmentation Result')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()