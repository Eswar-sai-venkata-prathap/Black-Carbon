"""
Dataset module for synthetic glacier hyperspectral data.
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from scipy.ndimage import gaussian_filter
from typing import Tuple

from utils.spectral import clean_snow_spectrum, apply_soot
from utils.noise import perlin_noise


class GlacierDataset(Dataset):
    """
    Synthetic hyperspectral glacier dataset with soot contamination.
    
    Generates realistic glacier patches with:
    - Hyperspectral snow reflectance (100 bands, 400-2500nm)
    - Spatially varying soot concentration patterns
    - High-soot segmentation masks
    
    Data is pre-generated for training efficiency.
    
    Args:
        num_patches: Number of patches to generate
        patch_size: Spatial size of each patch
        num_bands: Number of spectral bands
        wl_range: Wavelength range (start, end) in nm
        max_soot: Maximum soot concentration (ng/g)
        high_soot_thresh: Threshold for high-soot classification
        seed: Random seed for reproducibility
    """
    
    def __init__(
        self,
        num_patches: int,
        patch_size: int,
        num_bands: int,
        wl_range: Tuple[float, float],
        max_soot: float = 500.0,
        high_soot_thresh: float = 150.0,
        seed: int = 0
    ):
        self.num_patches = num_patches
        self.patch_size = patch_size
        self.num_bands = num_bands
        self.max_soot = max_soot
        self.high_soot_thresh = high_soot_thresh
        
        # Create wavelength array
        self.wavelengths = np.linspace(wl_range[0], wl_range[1], num_bands).astype(np.float32)
        self.clean_spectrum = clean_snow_spectrum(self.wavelengths)
        self.seed = seed
        
        # Pre-generate all data for speed
        print(f"  Generating {num_patches} patches...")
        self.data = self._generate_all()
        print(f"  Done!")
    
    def _generate_all(self):
        """Generate all patches upfront for training efficiency."""
        np.random.seed(self.seed)
        data = []
        
        for _ in range(self.num_patches):
            # Generate soot pattern using Perlin noise
            base = perlin_noise((self.patch_size, self.patch_size), scale=6, octaves=2)
            max_concentration = np.random.uniform(50, self.max_soot)
            soot = base * max_concentration
            soot = gaussian_filter(soot, sigma=1.0).astype(np.float32)
            
            # Generate spectral patch
            patch = apply_soot(self.clean_spectrum, self.wavelengths, soot, self.max_soot)
            
            # Add sensor noise
            patch += np.random.normal(0, 0.02, patch.shape).astype(np.float32)
            patch = np.clip(patch, 0, 1)
            
            # Create high-soot mask
            mask = (soot > self.high_soot_thresh).astype(np.float32)
            
            data.append((patch, soot, mask))
        
        return data
    
    def __len__(self) -> int:
        return self.num_patches
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get a single sample.
        
        Returns:
            Tuple of (patch, soot_concentration, high_soot_mask)
        """
        patch, soot, mask = self.data[idx]
        return (
            torch.from_numpy(patch),
            torch.from_numpy(soot).unsqueeze(0),
            torch.from_numpy(mask).unsqueeze(0)
        )
