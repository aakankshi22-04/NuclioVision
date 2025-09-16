# demo/run_demo.py
# Main script to run the NuclioVision demo

import torch
import sys
import os
sys.path.append(os.path.dirname(__file__))

from inference import MinimalNuclioVision, run_inference
from demo_utils import load_config, load_patch
import argparse
import os

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Run NuclioVision demo')
    parser.add_argument('--patch', type=str, required=True,
                        help='Path to input patch')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--config', type=str, default='nucliovision_demo/config.yaml',
                        help='Path to configuration file')
    parser.add_argument('--output', type=str, default='results/',
                        help='Output directory for results')
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Create output directory if it doesn't exist
    os.makedirs(args.output, exist_ok=True)
    
    # Check for CUDA availability
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Initialize model
    model = MinimalNuclioVision(num_classes=config['model']['num_classes']).to(device)
    
    # Load checkpoint
    model.load_checkpoint(args.checkpoint)
    
    # Run inference
    print("Running inference...")
    result = run_inference(args.patch, model, device)
    
    # Visualize result
    print("Visualizing result...")
    # Load the input patch as tensor for visualization
    input_tensor = load_patch(args.patch)
    
    # Use the visualizer from visualizer.py instead
    from visualizer import visualize_segmentation_result
    visualize_segmentation_result(input_tensor, result)
    
    # Save result
    output_path = os.path.join(args.output, 'segmentation_mask.pt')
    torch.save(result, output_path)
    print(f"Result saved to {output_path}")

if __name__ == "__main__":
    main()