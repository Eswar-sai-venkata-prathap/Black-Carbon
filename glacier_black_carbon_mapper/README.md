# Glacier Black Carbon Mapper with Hyperspectral CNN

Fast, optimized PyTorch project for black carbon (soot) concentration mapping on Himalayan glaciers using hyperspectral satellite imagery. Designed for Pixxel hyperspectral satellite applications in climate change monitoring.

## Overview

This project implements a U-Net convolutional neural network that performs dual-task learning:
- **Regression**: Predicts soot concentration (ng/g) from hyperspectral reflectance
- **Segmentation**: Identifies high-soot contamination zones (>150 ng/g)

Additionally, the model estimates accelerated glacier melt rates caused by reduced surface albedo from soot contamination.

## Project Structure

```
glacier_black_carbon_mapper/
├── config.py               # Configuration and hyperparameters
├── dataset.py              # GlacierDataset class for synthetic data
├── train.py                # Main training script
├── requirements.txt        # Python dependencies
├── README.md               # This file
│
├── models/                 # Neural network components
│   ├── __init__.py
│   ├── blocks.py          # ConvBlock building block
│   ├── unet.py            # U-Net architecture
│   └── loss.py            # Combined MSE + BCE loss
│
├── utils/                  # Utility functions
│   ├── __init__.py
│   ├── spectral.py        # Snow spectrum and soot absorption
│   ├── noise.py           # Perlin noise for terrain simulation
│   ├── melt.py            # Melt rate calculations
│   └── metrics.py         # Evaluation metrics
│
├── visualization/          # Plotting utilities
│   ├── __init__.py
│   ├── rgb.py             # RGB composite generation
│   └── plots.py           # All visualization functions
│
├── engine/                 # Training and evaluation
│   ├── __init__.py
│   ├── trainer.py         # Training loop with early stopping
│   └── evaluator.py       # Model evaluation
│
└── checkpoints/            # Saved model weights
    └── best_model.pth
```

## Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

## Usage

### Training

Run the complete training pipeline:

```bash
cd glacier_black_carbon_mapper
python train.py
```

### Configuration

Modify `config.py` to adjust hyperparameters:

```python
CONFIG = {
    'num_patches': 800,      # Number of training patches
    'patch_size': 32,        # Spatial patch size
    'num_bands': 100,        # Number of spectral bands
    'batch_size': 16,        # Training batch size
    'lr': 0.001,             # Learning rate
    'epochs': 20,            # Maximum epochs
    'patience': 5,           # Early stopping patience
}
```

## Expected Outputs

After training completes, you will find:

### Model Checkpoint
- `checkpoints/best_model.pth` - Trained U-Net weights

### Visualizations
| File | Description |
|------|-------------|
| `training_curves.png` | Training/validation loss curves |
| `sample_predictions.png` | Sample predictions vs ground truth |
| `spectral_signatures.png` | Clean vs soot-contaminated spectra |
| `glacier_melt_map.png` | Full glacier scene with melt prediction |
| `histograms.png` | Soot distribution and melt rate histograms |
| `confusion_matrix.png` | Segmentation performance matrix |

### Console Metrics
- **MAE/RMSE**: Concentration prediction accuracy (ng/g)
- **IoU/Dice**: Segmentation performance
- **Melt Rate**: Average predicted glacial melt acceleration (mm/day)

## Technical Details

### Spectral Processing
- Simulates hyperspectral reflectance (400-2500nm, 100 bands)
- Models realistic snow absorption features at 1030nm, 1500nm, 2000nm
- Black carbon absorption stronger at shorter wavelengths

### Melt Rate Model
Uses simplified energy balance:
```
Melt = Solar × (Clean_Albedo - Dirty_Albedo) × Time / Latent_Heat
```

### Model Architecture
- Lightweight U-Net with ~960K parameters
- Input projection: spectral bands → 32 features
- 3-level encoder/decoder with skip connections
- Dual output heads for regression and segmentation

## Device Support

Automatically detects and uses CUDA if available, otherwise falls back to CPU.

## License

Research use only. For commercial applications, contact the authors.

## Acknowledgments

Designed for applications with Pixxel hyperspectral satellites for Himalayan glacier monitoring and climate change research.
