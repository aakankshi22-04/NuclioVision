#!/usr/bin/env python3
"""Simple test script to verify environment"""

print("Testing basic imports...")

try:
    import torch
    print(f"✅ PyTorch: {torch.__version__}")
except ImportError as e:
    print(f"❌ PyTorch import error: {e}")

try:
    import numpy as np
    print(f"✅ NumPy: {np.__version__}")
except ImportError as e:
    print(f"❌ NumPy import error: {e}")

try:
    import matplotlib
    matplotlib.use('Agg')  # Use non-interactive backend
    import matplotlib.pyplot as plt
    print("✅ Matplotlib: OK")
except ImportError as e:
    print(f"❌ Matplotlib import error: {e}")

try:
    import cv2
    print(f"✅ OpenCV: {cv2.__version__}")
except ImportError as e:
    print(f"❌ OpenCV import error: {e}")

print("Basic environment test completed!")