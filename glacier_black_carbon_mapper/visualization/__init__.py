"""
Visualization module for Glacier Black Carbon Mapper.
"""

from .rgb import rgb_comp
from .plots import (
    plot_curves,
    plot_samples,
    plot_spectra,
    plot_glacier,
    plot_hists,
    plot_cm,
)

__all__ = [
    'rgb_comp',
    'plot_curves',
    'plot_samples',
    'plot_spectra',
    'plot_glacier',
    'plot_hists',
    'plot_cm',
]
