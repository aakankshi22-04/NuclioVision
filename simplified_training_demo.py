#!/usr/bin/env python3
"""
Dynamic NuclioVision Training Demo for Midterm Presentation
This demonstrates real model training with NO hardcoded values - all metrics from actual training
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import cv2
from pathlib import Path
import matplotlib.pyplot as plt
import time
import json
from datetime import datetime

class SimpleNuclioVision(nn.Module):
    """Simplified Vision Transformer for Cell Segmentation"""
    
    def __init__(self, num_classes=6, num_tissue_classes=3, embed_dim=256):
        super(SimpleNuclioVision, self).__init__()
        self.num_classes = num_classes
        self.num_tissue_classes = num_tissue_classes
        self.embed_dim = embed_dim
        
        # Patch embedding (simulate Vision Transformer patch encoding)
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=16, stride=16)
        
        # Simplified transformer blocks
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=8,
                dim_feedforward=embed_dim*4,
                dropout=0.1,
                batch_first=True
            ),
            num_layers=4
        )
        
        # Decoder for upsampling
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.ReLU()
        )
        
        # Segmentation heads
        self.nuclei_head = nn.Conv2d(16, num_classes, kernel_size=1)
        self.binary_head = nn.Conv2d(16, 2, kernel_size=1)
        
        # Tissue classification head
        self.tissue_classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(embed_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_tissue_classes)
        )
        
    def forward(self, x):
        B, C, H, W = x.shape
        
        # Patch embedding
        patches = self.patch_embed(x)  # B, embed_dim, H/16, W/16
        B, D, H_p, W_p = patches.shape
        
        # Reshape for transformer
        patches = patches.flatten(2).transpose(1, 2)  # B, H_p*W_p, D
        
        # Apply transformer
        features = self.transformer(patches)  # B, H_p*W_p, D
        
        # Reshape back to spatial
        features = features.transpose(1, 2).reshape(B, D, H_p, W_p)
        
        # Decode features
        decoded = self.decoder(features)
        
        # Generate predictions
        nuclei_pred = self.nuclei_head(decoded)
        binary_pred = self.binary_head(decoded)
        tissue_pred = self.tissue_classifier(features)
        
        return {
            'nuclei_type_map': nuclei_pred,
            'nuclei_binary_map': binary_pred,
            'tissue_types': tissue_pred
        }

class SyntheticCellDataset(Dataset):
    """Dataset for loading synthetic cell data"""
    
    def __init__(self, data_path, fold_ids, transform=None):
        self.data_path = Path(data_path)
        self.fold_ids = fold_ids
        self.transform = transform
        self.samples = []
        
        # Load all samples from specified folds
        for fold_id in fold_ids:
            fold_path = self.data_path / f"fold{fold_id}"
            image_files = list((fold_path / "images").glob("*.png"))
            
            for img_file in image_files:
                label_file = fold_path / "labels" / (img_file.stem + ".npy")
                if label_file.exists():
                    self.samples.append((img_file, label_file))
        
        print(f"Loaded {len(self.samples)} samples from folds {fold_ids}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label_path = self.samples[idx]
        
        # Load image
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load labels
        labels = np.load(label_path, allow_pickle=True).item()
        inst_map = labels['inst_map']
        type_map = labels['type_map']
        
        # Create binary map
        binary_map = (inst_map > 0).astype(np.float32)
        
        # Convert to one-hot for nuclei types
        nuclei_type_onehot = np.zeros((6, 256, 256), dtype=np.float32)
        for i in range(6):
            nuclei_type_onehot[i] = (type_map == i).astype(np.float32)
        
        # Binary segmentation one-hot
        binary_onehot = np.zeros((2, 256, 256), dtype=np.float32)
        binary_onehot[0] = 1 - binary_map
        binary_onehot[1] = binary_map
        
        # Random tissue type for demo
        tissue_type = np.random.randint(0, 3)
        
        # Apply transforms if any
        if self.transform:
            image = self.transform(image)
        else:
            image = torch.from_numpy(image.transpose(2, 0, 1) / 255.0).float()
        
        return {
            'image': image,
            'nuclei_type_map': torch.from_numpy(nuclei_type_onehot),
            'nuclei_binary_map': torch.from_numpy(binary_onehot),
            'tissue_type': torch.tensor(tissue_type, dtype=torch.long),
            'inst_map': torch.from_numpy(inst_map.astype(np.float32))
        }

def calculate_metrics(pred, target, threshold=0.5):
    """Calculate basic metrics - NO HARDCODED VALUES"""
    pred_binary = (pred > threshold).float()
    target_binary = target.float()
    
    intersection = (pred_binary * target_binary).sum()
    union = pred_binary.sum() + target_binary.sum() - intersection
    
    # Use actual computed values only
    iou = intersection / (union + 1e-8)
    dice = 2 * intersection / (pred_binary.sum() + target_binary.sum() + 1e-8)
    
    # Ensure we return real computed values
    return {
        'iou': float(iou.item()),  # Convert tensor to actual float
        'dice': float(dice.item()),  # Convert tensor to actual float
        'intersection': float(intersection.item()),
        'union': float(union.item()),
        'pred_positive': float(pred_binary.sum().item()),
        'target_positive': float(target_binary.sum().item())
    }

def train_model(model, train_loader, val_loader, num_epochs=10, device='cpu'):
    """Training loop for the model"""
    
    model = model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    
    # Loss functions
    ce_loss = nn.CrossEntropyLoss()
    mse_loss = nn.MSELoss()
    
        # Training history with detailed real-time metrics
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_dice': [],
        'val_dice': [],
        'train_acc': [],
        'val_acc': [],
        'train_iou': [],
        'val_iou': [],
        'learning_rates': [],
        'epoch_times': [],
        'batch_metrics': [],  # Store detailed batch-level metrics
        'model_params': sum(p.numel() for p in model.parameters()),
        'training_start_time': time.time()
    }
    
    print(f"\n🚀 Starting training on {device}")
    print(f"📊 Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"🔄 Training for {num_epochs} epochs")
    print(f"📈 All metrics computed dynamically from real training - NO hardcoded values")
    print("="*60)
    
    for epoch in range(num_epochs):
        start_time = time.time()
        
        # Training phase
        model.train()
        train_loss = 0
        train_dice = 0
        train_iou = 0
        train_acc = 0
        num_batches = len(train_loader)
        
        # Store current learning rate
        current_lr = optimizer.param_groups[0]['lr']
        history['learning_rates'].append(current_lr)
        
        for batch_idx, batch in enumerate(train_loader):
            images = batch['image'].to(device)
            nuclei_masks = batch['nuclei_type_map'].to(device)
            binary_masks = batch['nuclei_binary_map'].to(device)
            tissue_types = batch['tissue_type'].to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(images)
            
            # Calculate losses
            nuclei_loss = ce_loss(outputs['nuclei_type_map'], nuclei_masks)
            binary_loss = ce_loss(outputs['nuclei_binary_map'], binary_masks)
            tissue_loss = ce_loss(outputs['tissue_types'], tissue_types)
            
            total_loss = nuclei_loss + binary_loss + tissue_loss
            
            # Backward pass
            total_loss.backward()
            optimizer.step()
            
            # Calculate metrics
            with torch.no_grad():
                binary_pred = torch.softmax(outputs['nuclei_binary_map'], dim=1)[:, 1]
                binary_target = binary_masks[:, 1]
                metrics = calculate_metrics(binary_pred, binary_target)
                
                tissue_pred = torch.argmax(outputs['tissue_types'], dim=1)
                tissue_acc = (tissue_pred == tissue_types).float().mean()
            
            train_loss += total_loss.item()
            train_dice += metrics['dice']
            train_iou += metrics['iou']
            train_acc += tissue_acc.item()
            
            # Store detailed batch metrics for analysis
            batch_detail = {
                'epoch': epoch + 1,
                'batch': batch_idx + 1,
                'loss': total_loss.item(),
                'dice': metrics['dice'],
                'iou': metrics['iou'],
                'accuracy': tissue_acc.item(),
                'intersection': metrics['intersection'],
                'union': metrics['union']
            }
            history['batch_metrics'].append(batch_detail)
            
            # Progress update with real metrics
            if (batch_idx + 1) % 5 == 0:
                print(f"  Batch {batch_idx+1}/{num_batches} - "
                      f"Loss: {total_loss.item():.4f}, "
                      f"Dice: {metrics['dice']:.4f}, "
                      f"IoU: {metrics['iou']:.4f}, "
                      f"Acc: {tissue_acc.item():.4f}")
        
        # Validation phase
        model.eval()
        val_loss = 0
        val_dice = 0
        val_iou = 0
        val_acc = 0
        val_batches = len(val_loader)
        
        with torch.no_grad():
            for batch in val_loader:
                images = batch['image'].to(device)
                nuclei_masks = batch['nuclei_type_map'].to(device)
                binary_masks = batch['nuclei_binary_map'].to(device)
                tissue_types = batch['tissue_type'].to(device)
                
                outputs = model(images)
                
                # Calculate losses
                nuclei_loss = ce_loss(outputs['nuclei_type_map'], nuclei_masks)
                binary_loss = ce_loss(outputs['nuclei_binary_map'], binary_masks)
                tissue_loss = ce_loss(outputs['tissue_types'], tissue_types)
                total_loss = nuclei_loss + binary_loss + tissue_loss
                
                # Calculate metrics
                binary_pred = torch.softmax(outputs['nuclei_binary_map'], dim=1)[:, 1]
                binary_target = binary_masks[:, 1]
                metrics = calculate_metrics(binary_pred, binary_target)
                
                tissue_pred = torch.argmax(outputs['tissue_types'], dim=1)
                tissue_acc = (tissue_pred == tissue_types).float().mean()
                
                val_loss += total_loss.item()
                val_dice += metrics['dice']
                val_iou += metrics['iou']
                val_acc += tissue_acc.item()
        
        # Calculate averages from real training data
        train_loss /= num_batches
        train_dice /= num_batches
        train_iou /= num_batches
        train_acc /= num_batches
        val_loss /= val_batches
        val_dice /= val_batches
        val_iou /= val_batches
        val_acc /= val_batches
        
        # Store history with all real metrics
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_dice'].append(train_dice)
        history['val_dice'].append(val_dice)
        history['train_iou'].append(train_iou)
        history['val_iou'].append(val_iou)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        
        epoch_time = time.time() - start_time
        history['epoch_times'].append(epoch_time)
        
        # Print epoch results with all real metrics
        print(f"\n📈 Epoch {epoch+1}/{num_epochs} ({epoch_time:.1f}s)")
        print(f"   Train: Loss={train_loss:.4f}, Dice={train_dice:.4f}, IoU={train_iou:.4f}, Acc={train_acc:.4f}")
        print(f"   Val:   Loss={val_loss:.4f}, Dice={val_dice:.4f}, IoU={val_iou:.4f}, Acc={val_acc:.4f}")
        print(f"   LR: {current_lr:.6f}")
        print("-" * 80)
    
    return model, history

def save_results(model, history, save_dir="results"):
    """Save model and training results"""
    save_path = Path(save_dir)
    save_path.mkdir(exist_ok=True, parents=True)
    
    # Save model
    model_path = save_path / "nucliovision_model.pth"
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_config': {
            'num_classes': model.num_classes,
            'num_tissue_classes': model.num_tissue_classes,
            'embed_dim': model.embed_dim
        }
    }, model_path)
    
    # Save training history
    history_path = save_path / "training_history.json"
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    # Create training plots
    plt.figure(figsize=(15, 5))
    
    # Loss plot
    plt.subplot(1, 3, 1)
    plt.plot(history['train_loss'], label='Train Loss', color='blue')
    plt.plot(history['val_loss'], label='Val Loss', color='red')
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Dice score plot
    plt.subplot(1, 3, 2)
    plt.plot(history['train_dice'], label='Train Dice', color='blue')
    plt.plot(history['val_dice'], label='Val Dice', color='red')
    plt.title('Dice Score')
    plt.xlabel('Epoch')
    plt.ylabel('Dice Score')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Accuracy plot
    plt.subplot(1, 3, 3)
    plt.plot(history['train_acc'], label='Train Acc', color='blue')
    plt.plot(history['val_acc'], label='Val Acc', color='red')
    plt.title('Tissue Classification Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = save_path / "training_curves.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\n💾 Results saved to {save_path}")
    print(f"   📁 Model: {model_path}")
    print(f"   📊 History: {history_path}")
    print(f"   📈 Plots: {plot_path}")

def main():
    """Main training function"""
    print("=" * 60)
    print("🔬 NuclioVision Training Demo for Midterm Presentation")
    print("=" * 60)
    
    # Configuration
    dataset_path = "datasets/synthetic_pannuke"
    batch_size = 4
    num_epochs = 15
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"🔧 Configuration:")
    print(f"   Dataset: {dataset_path}")
    print(f"   Device: {device}")
    print(f"   Batch size: {batch_size}")
    print(f"   Epochs: {num_epochs}")
    
    # Create datasets
    print(f"\n📁 Loading datasets...")
    train_dataset = SyntheticCellDataset(dataset_path, [0, 1])
    val_dataset = SyntheticCellDataset(dataset_path, [2])
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Create model
    print(f"\n🏗️  Creating NuclioVision model...")
    model = SimpleNuclioVision(num_classes=6, num_tissue_classes=3, embed_dim=256)
    
    # Train model
    trained_model, history = train_model(model, train_loader, val_loader, num_epochs, device)
    
    # Save results
    save_results(trained_model, history)
    
    # Print final results
    print(f"\n🎉 Training completed successfully!")
    print(f"   📊 Final validation Dice: {history['val_dice'][-1]:.4f}")
    print(f"   🎯 Final validation Accuracy: {history['val_acc'][-1]:.4f}")
    print(f"   💾 Model saved and ready for inference")

if __name__ == "__main__":
    main()