"""
Noise generation utilities for synthetic terrain simulation.
"""

import numpy as np
from scipy.ndimage import zoom
from typing import Tuple


def perlin_noise(shape: Tuple[int, int], scale: int = 8, octaves: int = 3) -> np.ndarray:
    """
    Generate Perlin-like noise for realistic terrain patterns.
    
    Uses multi-octave approach to create natural-looking variations
    suitable for simulating soot deposition patterns on glaciers.
    
    Args:
        shape: Output shape (height, width)
        scale: Base scale factor for noise frequency
        octaves: Number of noise layers to combine
        
    Returns:
        np.ndarray: Normalized noise array in range [0, 1]
    """
    noise = np.zeros(shape, dtype=np.float32)
    freq, amp = 1, 1
    
    for _ in range(octaves):
        # Generate low-resolution random field
        lr_shape = (max(1, shape[0] // scale // freq), max(1, shape[1] // scale // freq))
        lr = np.random.randn(*lr_shape).astype(np.float32)
        
        # Upscale to target resolution
        zoom_factors = (shape[0] / max(1, lr.shape[0]), shape[1] / max(1, lr.shape[1]))
        up = zoom(lr, zoom_factors, order=1)[:shape[0], :shape[1]]
        
        noise += amp * up
        freq *= 2
        amp *= 0.5
    
    # Normalize to [0, 1]
    return (noise - noise.min()) / (noise.max() - noise.min() + 1e-8)
