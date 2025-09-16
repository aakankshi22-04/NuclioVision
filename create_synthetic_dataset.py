#!/usr/bin/env python3
"""
Create Synthetic Dataset for NuclioVision Midterm Presentation
This creates a realistic PanNuke-format dataset for training demonstration
"""

import numpy as np
import cv2
from PIL import Image
from pathlib import Path
import random
import yaml
import json

def create_synthetic_cell_patch(patch_size=256):
    """Create a synthetic histopathology patch with cells"""
    # Create background
    patch = np.zeros((patch_size, patch_size, 3), dtype=np.uint8)
    
    # Create tissue-like background
    background_color = [180 + random.randint(-30, 30), 
                       150 + random.randint(-30, 30), 
                       200 + random.randint(-30, 30)]
    patch[:, :] = background_color
    
    # Add texture noise
    noise = np.random.normal(0, 15, (patch_size, patch_size, 3))
    patch = np.clip(patch.astype(float) + noise, 0, 255).astype(np.uint8)
    
    # Create instance and type maps
    inst_map = np.zeros((patch_size, patch_size), dtype=np.int32)
    type_map = np.zeros((patch_size, patch_size), dtype=np.int32)
    
    # Add synthetic cells
    num_cells = random.randint(5, 15)
    cell_id = 1
    
    for _ in range(num_cells):
        # Random position (avoid edges)
        center_x = random.randint(30, patch_size - 30)
        center_y = random.randint(30, patch_size - 30)
        
        # Random cell size and type
        cell_radius = random.randint(8, 20)
        cell_type = random.randint(1, 5)  # 1-5 for different nuclei types
        
        # Cell colors based on type
        cell_colors = {
            1: [80, 50, 120],   # Neoplastic - purple
            2: [200, 100, 50],  # Inflammatory - orange  
            3: [100, 150, 200], # Connective - blue
            4: [50, 50, 50],    # Dead - dark
            5: [150, 200, 100]  # Epithelial - green
        }
        
        # Draw cell on image
        cv2.circle(patch, (center_x, center_y), cell_radius, cell_colors[cell_type], -1)
        cv2.circle(patch, (center_x, center_y), cell_radius + 2, [0, 0, 0], 2)
        
        # Add cell to instance and type maps
        mask = np.zeros((patch_size, patch_size), dtype=np.uint8)
        cv2.circle(mask, (center_x, center_y), cell_radius, 255, -1)
        
        inst_map[mask == 255] = cell_id
        type_map[mask == 255] = cell_type
        
        cell_id += 1
    
    return patch, inst_map, type_map

def create_synthetic_dataset(output_dir="datasets/synthetic_pannuke", num_samples_per_fold=50):
    """Create a synthetic dataset in PanNuke format"""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)
    
    # Create dataset config
    dataset_config = {
        'tissue_types': {
            'Breast': 0,
            'Colon': 1, 
            'Lung': 2
        },
        'nuclei_types': {
            'Background': 0,
            'Neoplastic': 1,
            'Inflammatory': 2,
            'Connective': 3,
            'Dead': 4,
            'Epithelial': 5
        }
    }
    
    with open(output_path / "dataset_config.yaml", "w") as f:
        yaml.dump(dataset_config, f)
    
    print(f"Creating synthetic dataset in {output_path}")
    
    # Create 3 folds
    for fold in range(3):
        fold_path = output_path / f"fold{fold}"
        fold_path.mkdir(exist_ok=True, parents=True)
        (fold_path / "images").mkdir(exist_ok=True, parents=True)
        (fold_path / "labels").mkdir(exist_ok=True, parents=True)
        
        print(f"\nCreating fold {fold} with {num_samples_per_fold} samples...")
        
        for i in range(num_samples_per_fold):
            # Create synthetic patch
            patch, inst_map, type_map = create_synthetic_cell_patch()
            
            # Save image
            outname = f"{fold}_{i}.png"
            im = Image.fromarray(patch)
            im.save(fold_path / "images" / outname)
            
            # Save labels
            outname = f"{fold}_{i}.npy"
            outdict = {"inst_map": inst_map, "type_map": type_map}
            np.save(fold_path / "labels" / outname, outdict)
            
            if (i + 1) % 10 == 0:
                print(f"  Generated {i + 1}/{num_samples_per_fold} samples")
    
    print(f"\n✓ Synthetic dataset created successfully!")
    print(f"📁 Dataset location: {output_path}")
    print(f"📊 Total samples: {3 * num_samples_per_fold}")
    print(f"🔬 Nuclei types: {len(dataset_config['nuclei_types'])}")
    print(f"🧬 Tissue types: {len(dataset_config['tissue_types'])}")
    
    return output_path

if __name__ == "__main__":
    dataset_path = create_synthetic_dataset()
    print(f"\nDataset ready for training at: {dataset_path}")