# dummy_checkpoint.py
# This is a placeholder for a model checkpoint

import torch
import os

# Create a dummy state dict
dummy_state = {
    'model_state_dict': {
        'dummy_layer.weight': torch.randn(6, 3, 1, 1),  # Match the dummy layer in MinimalNuclioVision
        'dummy_layer.bias': torch.randn(6)
    },
    'epoch': 100,
    'loss': 0.1234
}

# Save the dummy checkpoint
os.makedirs('checkpoints', exist_ok=True)
torch.save(dummy_state, 'checkpoints/dummy_checkpoint.pth')