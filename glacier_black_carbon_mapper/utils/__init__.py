"""
Utilities module for Glacier Black Carbon Mapper.
Provides spectral processing, noise generation, melt calculations, and metrics.
"""

from .spectral import clean_snow_spectrum, apply_soot
from .noise import perlin_noise
from .melt import melt_rate
from .metrics import compute_metrics

__all__ = [
    'clean_snow_spectrum',
    'apply_soot',
    'perlin_noise',
    'melt_rate',
    'compute_metrics',
]
