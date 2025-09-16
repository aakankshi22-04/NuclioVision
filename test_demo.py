# test_demo.py
# Simple test to verify all components work

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for testing
import matplotlib.pyplot as plt
import cv2
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'nucliovision_demo'))

def test_imports():
    """Test that all our modules can be imported"""
    print("Testing imports...")
    try:
        from architecture_visualizer import visualize_nucliovision_architecture
        from visualizer import visualize_segmentation_result
        from inference import MinimalNuclioVision, run_inference
        from demo_utils import load_config
        print("✓ All imports successful")
        return True
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False

def test_model_creation():
    """Test model creation and loading"""
    print("Testing model creation...")
    try:
        from nucliovision_demo.inference import MinimalNuclioVision
        
        model = MinimalNuclioVision(num_classes=6)
        print(f"✓ Model created successfully with {sum(p.numel() for p in model.parameters())} parameters")
        
        # Test loading checkpoint
        if os.path.exists('checkpoints/dummy_checkpoint.pth'):
            model.load_checkpoint('checkpoints/dummy_checkpoint.pth')
            print("✓ Checkpoint loaded successfully")
        else:
            print("⚠ No checkpoint found, using random weights")
        
        return True
    except Exception as e:
        print(f"✗ Model creation error: {e}")
        return False

def test_synthetic_data():
    """Test synthetic data creation"""
    print("Testing synthetic data creation...")
    try:
        # Create a simple synthetic patch
        patch = np.random.randint(0, 255, (1024, 1024, 3), dtype=np.uint8)
        
        # Add some circular structures to simulate nuclei
        for _ in range(5):
            center = (np.random.randint(100, 924), np.random.randint(100, 924))
            cv2.circle(patch, center, 25, (100, 50, 150), -1)
        
        # Save the patch
        os.makedirs('samples', exist_ok=True)
        cv2.imwrite('samples/test_patch.png', patch)
        print("✓ Synthetic patch created and saved")
        return True
    except Exception as e:
        print(f"✗ Synthetic data creation error: {e}")
        return False

def test_inference():
    """Test inference pipeline"""
    print("Testing inference...")
    try:
        from nucliovision_demo.inference import MinimalNuclioVision, run_inference
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = MinimalNuclioVision(num_classes=6).to(device)
        
        if os.path.exists('checkpoints/dummy_checkpoint.pth'):
            model.load_checkpoint('checkpoints/dummy_checkpoint.pth')
        
        if os.path.exists('samples/test_patch.png'):
            result = run_inference('samples/test_patch.png', model, device)
            print(f"✓ Inference successful, output shape: {result.shape}")
            return True
        else:
            print("⚠ No test patch found")
            return False
    except Exception as e:
        print(f"✗ Inference error: {e}")
        return False

def main():
    print("="*50)
    print("    NuclioVision DEMO COMPONENT TEST")
    print("="*50)
    
    tests = [
        test_imports,
        test_model_creation,
        test_synthetic_data,
        test_inference
    ]
    
    results = []
    for test in tests:
        results.append(test())
        print()
    
    print("="*50)
    print("TEST SUMMARY:")
    print(f"Passed: {sum(results)}/{len(results)} tests")
    if all(results):
        print("🎉 All tests passed! Demo is ready.")
    else:
        print("⚠ Some tests failed. Check errors above.")
    print("="*50)

if __name__ == "__main__":
    main()