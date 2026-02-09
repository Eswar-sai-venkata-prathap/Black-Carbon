"""
Glacier melt rate calculation utilities.
"""

import numpy as np


def melt_rate(soot: np.ndarray, solar: float = 800.0) -> np.ndarray:
    """
    Calculate glacier melt rate based on soot contamination.
    
    Uses a simplified energy balance model where soot reduces
    surface albedo, increasing absorbed solar radiation and
    accelerating melt.
    
    Args:
        soot: Soot concentration array (ng/g)
        solar: Incoming solar radiation (W/m²), default 800
        
    Returns:
        np.ndarray: Melt rate in mm/day
        
    Notes:
        - Clean snow albedo assumed to be 0.85
        - Latent heat of fusion: 334,000 J/kg
        - Conversion to daily rate over 12 hours of sunlight
    """
    # Calculate dirty snow albedo (decreases with soot)
    dirty_alb = np.clip(0.85 - 0.15 * np.log10(1 + soot / 50), 0.2, 0.85)
    
    # Calculate melt rate from absorbed radiation difference
    # Formula: (absorbed energy) * (time) / (latent heat)
    melt = solar * (0.85 - dirty_alb) * 12 * 3600 / 334000
    
    return np.clip(melt, 0, 50)
