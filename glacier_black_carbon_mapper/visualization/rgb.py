"""
RGB composite generation from hyperspectral data.
"""

import numpy as np


def rgb_comp(patch: np.ndarray, wavelengths: np.ndarray) -> np.ndarray:
    """
    Create RGB composite from hyperspectral patch.
    
    Extracts bands closest to 650nm (Red), 550nm (Green), and 450nm (Blue)
    to create a natural-looking color image.
    
    Args:
        patch: Hyperspectral patch with shape (bands, height, width)
        wavelengths: Array of wavelength values in nm
        
    Returns:
        RGB image with shape (height, width, 3) normalized to [0, 1]
    """
    # Find indices for R, G, B wavelengths
    r_idx = np.argmin(np.abs(wavelengths - 650))
    g_idx = np.argmin(np.abs(wavelengths - 550))
    b_idx = np.argmin(np.abs(wavelengths - 450))
    
    # Stack RGB channels
    rgb = np.stack([patch[r_idx], patch[g_idx], patch[b_idx]], axis=-1)
    
    # Normalize and enhance contrast
    rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8)
    rgb = np.clip(rgb * 1.5, 0, 1)
    
    return rgb
