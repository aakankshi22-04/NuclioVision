#!/usr/bin/env python3
"""
NuclioVision Transformer Encoding Demo for Mid-semester Presentation
Focus: Data preprocessing → Patch extraction → Embedding → Transformer encoder
"""

import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from pathlib import Path
import cv2
import time

class TransformerEncodingDemo:
    """Demonstration of NuclioVision Transformer encoding phase"""
    
    def __init__(self, output_dir: str = "transformer_demo_outputs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Set matplotlib backend for headless operation
        import matplotlib
        matplotlib.use('Agg')
        
    def print_step(self, step_num: int, title: str):
        """Print formatted step header"""
        print(f"\n{'='*80}")
        print(f"STEP {step_num}: {title}")
        print(f"{'='*80}")
        
    def create_sample_image(self, size: int = 256) -> np.ndarray:
        """Create synthetic histopathology-like image"""
        print("🔬 Creating synthetic histopathology image...")
        
        # Base tissue background
        image = np.full((size, size, 3), [240, 200, 220], dtype=np.uint8)
        
        # Add noise for texture
        noise = np.random.normal(0, 15, (size, size, 3))
        image = np.clip(image + noise, 0, 255).astype(np.uint8)
        
        # Add nuclei-like structures
        num_nuclei = np.random.randint(15, 25)
        for i in range(num_nuclei):
            center = (np.random.randint(30, size-30), np.random.randint(30, size-30))
            radius = np.random.randint(8, 15)
            color = [60 + np.random.randint(0, 60), 40 + np.random.randint(0, 40), 120 + np.random.randint(0, 40)]
            cv2.circle(image, center, radius, color, -1)
            cv2.circle(image, center, max(2, radius//3), [c-20 for c in color], -1)
        
        print(f"✅ Generated image with {num_nuclei} nuclei")
        return image
    
    def demonstrate_preprocessing(self, image: np.ndarray) -> np.ndarray:
        """Step 1: Data preprocessing"""
        self.print_step(1, "DATA PREPROCESSING")
        
        print("🔄 Applying preprocessing pipeline:")
        print("   • Resizing to 256x256")
        print("   • Normalization to [0, 1]")
        print("   • Converting to RGB format")
        
        if image.shape[:2] != (256, 256):
            image = cv2.resize(image, (256, 256))
        
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        image_normalized = image.astype(np.float32) / 255.0
        
        # Save visualization
        plt.figure(figsize=(8, 8))
        plt.imshow(image_normalized)
        plt.title("Preprocessed Histopathology Image\\n(256×256, RGB, Normalized)")
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(self.output_dir / "1_preprocessed_image.png", dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"   💾 Saved: {self.output_dir}/1_preprocessed_image.png")
        return image_normalized
    
    def demonstrate_patch_extraction(self, image: np.ndarray, patch_size: int = 16):
        """Step 2: Patch extraction"""
        self.print_step(2, "PATCH EXTRACTION")
        
        print(f"✂️  Extracting {patch_size}×{patch_size} patches:")
        
        # Convert to tensor
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
        
        # Extract patches
        patches = image_tensor.unfold(2, patch_size, patch_size).unfold(3, patch_size, patch_size)
        batch_size, channels, num_patches_h, num_patches_w, ph, pw = patches.shape
        patches = patches.contiguous().view(batch_size, channels, num_patches_h * num_patches_w, ph * pw)
        patches = patches.permute(0, 2, 1, 3).contiguous().view(batch_size, num_patches_h * num_patches_w, -1)
        
        num_patches = num_patches_h * num_patches_w
        patch_dim = channels * patch_size * patch_size
        
        print(f"   • Number of patches: {num_patches}")
        print(f"   • Patches per row/col: {num_patches_h}×{num_patches_w}")
        print(f"   • Patch dimension: {patch_dim}")
        print(f"   • Output tensor shape: {patches.shape}")
        
        # Visualize patches
        fig, axes = plt.subplots(2, 2, figsize=(12, 12))
        
        # Original with grid
        axes[0, 0].imshow(image)
        axes[0, 0].set_title("Original Image with Patch Grid")
        for i in range(0, 256, patch_size):
            axes[0, 0].axhline(y=i, color='red', linewidth=1, alpha=0.7)
            axes[0, 0].axvline(x=i, color='red', linewidth=1, alpha=0.7)
        axes[0, 0].axis('off')
        
        # Sample patches
        sample_indices = [10, 50, 100]
        for idx, patch_idx in enumerate(sample_indices):
            if patch_idx < num_patches:
                patch = patches[0, patch_idx].view(channels, patch_size, patch_size)
                patch_img = patch.permute(1, 2, 0).numpy()
                row, col = (idx + 1) // 2, (idx + 1) % 2
                axes[row, col].imshow(patch_img)
                axes[row, col].set_title(f"Patch {patch_idx}")
                axes[row, col].axis('off')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / "2_patch_extraction.png", dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"   💾 Saved: {self.output_dir}/2_patch_extraction.png")
        return patches
    
    def demonstrate_embedding(self, patches: torch.Tensor, embed_dim: int = 256):
        """Step 3: Patch embedding and positional encoding"""
        self.print_step(3, "PATCH EMBEDDING & POSITIONAL ENCODING")
        
        batch_size, num_patches, patch_dim = patches.shape
        print(f"🔢 Converting patches to embeddings (dim={embed_dim})")
        print(f"   • Input patches shape: {patches.shape}")
        
        # Linear projection
        patch_embed = torch.nn.Linear(patch_dim, embed_dim)
        embedded_patches = patch_embed(patches.float())
        
        # Add [CLS] token
        cls_token = torch.nn.Parameter(torch.randn(1, 1, embed_dim))
        cls_tokens = cls_token.expand(batch_size, -1, -1)
        embedded_patches = torch.cat([cls_tokens, embedded_patches], dim=1)
        
        # Positional encoding
        seq_len = embedded_patches.shape[1]
        pos_embed = torch.nn.Parameter(torch.randn(1, seq_len, embed_dim))
        embedded_patches = embedded_patches + pos_embed
        
        print(f"   • Final embedding shape: {embedded_patches.shape}")
        
        # Visualize embeddings
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        patch_embeds_viz = embedded_patches[0, 1:, :64].detach().numpy()
        im1 = axes[0, 0].imshow(patch_embeds_viz.T, aspect='auto', cmap='viridis')
        axes[0, 0].set_title("Patch Embeddings (first 64 dims)")
        axes[0, 0].set_xlabel("Patch Index")
        axes[0, 0].set_ylabel("Embedding Dimension")
        plt.colorbar(im1, ax=axes[0, 0])
        
        pos_enc_viz = pos_embed[0, :, :64].detach().numpy()
        im2 = axes[0, 1].imshow(pos_enc_viz.T, aspect='auto', cmap='plasma')
        axes[0, 1].set_title("Positional Encoding")
        plt.colorbar(im2, ax=axes[0, 1])
        
        embed_mean = embedded_patches.mean(dim=-1)[0].detach().numpy()
        axes[1, 0].plot(embed_mean)
        axes[1, 0].set_title("Mean Embedding Values")
        axes[1, 0].grid(True)
        
        embed_norm = torch.norm(embedded_patches, dim=-1)[0].detach().numpy()
        axes[1, 1].plot(embed_norm)
        axes[1, 1].set_title("Embedding Magnitude")
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / "3_patch_embedding.png", dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"   💾 Saved: {self.output_dir}/3_patch_embedding.png")
        return embedded_patches
    
    def demonstrate_transformer(self, embedded_patches: torch.Tensor, num_heads: int = 8, num_layers: int = 4):
        """Step 4: Transformer encoder"""
        self.print_step(4, "TRANSFORMER ENCODER")
        
        print(f"🤖 Processing through {num_layers} Transformer layers")
        print(f"   • Attention heads: {num_heads}")
        print(f"   • Embedding dimension: {embedded_patches.shape[-1]}")
        
        embed_dim = embedded_patches.shape[-1]
        encoder_layer = torch.nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim * 4,
            dropout=0.1, batch_first=True
        )
        transformer_encoder = torch.nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Process input
        with torch.no_grad():
            final_output = transformer_encoder(embedded_patches.float())
        
        print(f"   ✅ Final output shape: {final_output.shape}")
        
        # Simple attention visualization
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Show input vs output embeddings
        input_viz = embedded_patches[0, :, :64].detach().numpy()
        output_viz = final_output[0, :, :64].detach().numpy()
        
        im1 = axes[0].imshow(input_viz.T, aspect='auto', cmap='viridis')
        axes[0].set_title("Input Embeddings")
        plt.colorbar(im1, ax=axes[0])
        
        im2 = axes[1].imshow(output_viz.T, aspect='auto', cmap='plasma')
        axes[1].set_title("Transformer Output")
        plt.colorbar(im2, ax=axes[1])
        
        plt.tight_layout()
        plt.savefig(self.output_dir / "4_transformer_encoder.png", dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"   💾 Saved: {self.output_dir}/4_transformer_encoder.png")
        return final_output
    
    def create_architecture_diagram(self):
        """Create architecture visualization"""
        self.print_step(5, "ARCHITECTURE DIAGRAM")
        
        fig, ax = plt.subplots(1, 1, figsize=(14, 10))
        
        components = [
            {"name": "Input Image\\n(256×256×3)", "pos": (2, 9), "size": (2, 1), "color": "lightblue"},
            {"name": "Patch Extraction\\n(16×16 patches)", "pos": (2, 7.5), "size": (2, 1), "color": "lightgreen"},
            {"name": "Linear Projection", "pos": (2, 6), "size": (2, 1), "color": "lightcoral"},
            {"name": "Add [CLS] Token", "pos": (2, 4.5), "size": (2, 1), "color": "lightyellow"},
            {"name": "Positional\\nEncoding", "pos": (2, 3), "size": (2, 1), "color": "lightpink"},
            {"name": "Transformer\\nEncoder", "pos": (6, 4.5), "size": (3, 3), "color": "lavender"},
            {"name": "Encoded\\nRepresentation", "pos": (11, 5.5), "size": (2, 1), "color": "gold"},
        ]
        
        for comp in components:
            rect = patches.Rectangle(comp["pos"], comp["size"][0], comp["size"][1], 
                                   linewidth=2, edgecolor='black', facecolor=comp["color"])
            ax.add_patch(rect)
            
            text_x = comp["pos"][0] + comp["size"][0]/2
            text_y = comp["pos"][1] + comp["size"][1]/2
            ax.text(text_x, text_y, comp["name"], ha='center', va='center', 
                   fontsize=10, weight='bold')
        
        # Draw arrows
        arrows = [
            ((3, 9), (3, 8.5)), ((3, 7.5), (3, 7)), ((3, 6), (3, 5.5)),
            ((3, 4.5), (3, 4)), ((4, 4.5), (6, 5.5)), ((9, 6), (11, 6))
        ]
        
        for start, end in arrows:
            ax.annotate('', xy=end, xytext=start,
                       arrowprops=dict(arrowstyle='->', lw=2, color='red'))
        
        ax.set_xlim(0, 15)
        ax.set_ylim(1, 11)
        ax.set_aspect('equal')
        ax.axis('off')
        
        plt.title("NuclioVision Architecture: Input to Transformer Encoder\\n(Stopping before U-Net Decoder)", 
                 fontsize=16, weight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / "5_architecture_diagram.png", dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"   💾 Saved: {self.output_dir}/5_architecture_diagram.png")
    
    def run_complete_demo(self):
        """Run the complete demonstration"""
        print("🔬 NuclioVision TRANSFORMER ENCODING DEMO")
        print("Mid-semester Presentation: Input → Patches → Embeddings → Transformer Encoder")
        print("="*80)
        
        start_time = time.time()
        
        try:
            # Run demonstration steps
            sample_image = self.create_sample_image(256)
            preprocessed_image = self.demonstrate_preprocessing(sample_image)
            patches = self.demonstrate_patch_extraction(preprocessed_image, patch_size=16)
            embedded_patches = self.demonstrate_embedding(patches, embed_dim=256)
            final_output = self.demonstrate_transformer(embedded_patches, num_heads=8, num_layers=4)
            self.create_architecture_diagram()
            
            end_time = time.time()
            
            # Create summary
            with open(self.output_dir / "README.md", 'w') as f:
                f.write(f"""# NuclioVision Transformer Encoding Demo

## Generated Files
1. **1_preprocessed_image.png** - Input preprocessing
2. **2_patch_extraction.png** - Patch extraction visualization  
3. **3_patch_embedding.png** - Embeddings and positional encoding
4. **4_transformer_encoder.png** - Transformer processing
5. **5_architecture_diagram.png** - Architecture overview

## Key Results
- Input: 256×256×3 image
- Patches: {patches.shape[1]} patches of 16×16 pixels
- Embeddings: {embedded_patches.shape} with positional encoding
- Final output: {final_output.shape} from Transformer encoder

## Presentation Points
1. **Patch-based Processing**: Images processed as sequences
2. **Self-Attention**: Global context through attention mechanism
3. **Positional Encoding**: Maintains spatial relationships
4. **Multi-layer Processing**: Progressive feature refinement

Time: {end_time - start_time:.2f} seconds
""")
            
            print("\\n" + "="*80)
            print("🎉 DEMO COMPLETED SUCCESSFULLY!")
            print("="*80)
            print(f"⏱️  Total time: {end_time - start_time:.2f} seconds")
            print(f"📁 Outputs saved to: {self.output_dir}")
            print("\\n🎯 Ready for Mid-semester Presentation!")
            
        except Exception as e:
            print(f"\\n❌ Error: {e}")
            import traceback
            traceback.print_exc()

def main():
    """Main function"""
    demo = TransformerEncodingDemo()
    demo.run_complete_demo()

if __name__ == "__main__":
    main()