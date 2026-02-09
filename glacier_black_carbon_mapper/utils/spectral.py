"""
Spectral processing utilities for hyperspectral snow/ice analysis.
"""

import numpy as np


def clean_snow_spectrum(wl: np.ndarray) -> np.ndarray:
    """
    Generate a realistic clean snow reflectance spectrum.
    
    Models the spectral characteristics of pristine snow including:
    - High visible reflectance (~95%)
    - NIR absorption features
    - SWIR water absorption bands
    
    Args:
        wl: Wavelength array in nanometers
        
    Returns:
        np.ndarray: Reflectance spectrum for clean snow
    """
    spec = np.ones_like(wl, dtype=np.float32) * 0.95
    
    # NIR decrease
    nir = (wl > 800) & (wl < 1400)
    spec[nir] -= 0.15 * ((wl[nir] - 800) / 600)
    
    # Water absorption bands
    absorption_bands = [
        (1030, 0.08, 50),   # 1030nm band
        (1500, 0.25, 100),  # 1500nm band
        (2000, 0.45, 150),  # 2000nm band
    ]
    for center, depth, width in absorption_bands:
        spec -= depth * np.exp(-((wl - center) ** 2) / (2 * width ** 2))
    
    # SWIR decrease
    swir = wl > 1400
    spec[swir] -= 0.3 * ((wl[swir] - 1400) / 1100) ** 0.5
    
    return np.clip(spec, 0.05, 0.98)


def apply_soot(
    clean_spec: np.ndarray,
    wl: np.ndarray,
    soot_map: np.ndarray,
    max_soot: float = 500.0
) -> np.ndarray:
    """
    Apply black carbon (soot) absorption to clean snow spectrum.
    
    Models the darkening effect of soot contamination, which is
    stronger at shorter wavelengths due to BC absorption properties.
    
    Args:
        clean_spec: Clean snow reflectance spectrum
        wl: Wavelength array in nanometers
        soot_map: 2D array of soot concentration (ng/g)
        max_soot: Maximum soot concentration for normalization
        
    Returns:
        np.ndarray: Contaminated spectrum with shape (bands, height, width)
    """
    # Normalize soot concentration
    sn = soot_map / max_soot
    
    # Wavelength-dependent absorption (stronger at shorter wavelengths)
    wf = 1.0 - 0.6 * ((wl - 400) / 2100) ** 0.7
    
    # Apply absorption
    absorb = sn[:, :, None] * wf[None, None, :] * 0.7
    cont = clean_spec[None, None, :] * (1 - absorb)
    
    # Transpose to (bands, height, width) format
    return np.clip(cont, 0.01, 0.95).transpose(2, 0, 1).astype(np.float32)
