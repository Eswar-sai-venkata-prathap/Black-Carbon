"""
Configuration module for Glacier Black Carbon Mapper.
Centralizes all hyperparameters and device setup.
"""

import torch
import numpy as np
from typing import Dict, Any


# Optimized Configuration for faster execution
CONFIG: Dict[str, Any] = {
    # Data generation
    'num_patches': 800,
    'patch_size': 32,
    'num_bands': 100,
    'wavelength_start': 400,
    'wavelength_end': 2500,
    
    # Soot parameters
    'max_soot': 500,
    'high_soot_thresh': 150,
    
    # Dataset splits
    'train_size': 600,
    'val_size': 100,
    'test_size': 100,
    
    # Training parameters
    'batch_size': 16,
    'lr': 0.001,
    'epochs': 20,
    'patience': 5,
}


def get_device() -> str:
    """
    Detect and return the best available device (CUDA or CPU).
    
    Returns:
        str: 'cuda' if GPU is available, otherwise 'cpu'
    """
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
