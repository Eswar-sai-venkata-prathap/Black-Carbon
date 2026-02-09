# Glacier Black Carbon Mapper with Hyperspectral CNN

## Overview

This project implements a deep learning pipeline for mapping black carbon (soot) contamination on Himalayan glaciers using synthetic hyperspectral satellite imagery, directly relevant to climate change monitoring applications for companies like **Pixxel** (hyperspectral Earth observation satellites).

## Key Features

- **Synthetic Hyperspectral Data Generation**: Creates 2,500 physics-based 64×64 pixel patches with 300 spectral bands (400-2500nm), simulating Pixxel sensor capabilities. Includes realistic Himalayan glacier textures (Perlin noise), wind-driven soot deposition patterns, and ice absorption features.

- **U-Net CNN Architecture**: Encoder-decoder network with skip connections processing 300-channel hyperspectral input. Dual-head output for pixel-wise soot concentration regression (ng/g) and binary high-contamination segmentation.

- **Melt Acceleration Estimation**: Post-processing module converts predicted soot concentrations to albedo reduction and estimates accelerated melt rates (mm/day) using simplified energy balance calculations.

- **Comprehensive Evaluation**: Reports MAE/RMSE for concentration prediction, IoU/Dice for segmentation, and generates visualizations including spectral signatures, training curves, and glacier-scale melt maps.

## Climate Relevance

Black carbon deposition on Himalayan glaciers significantly reduces surface albedo, accelerating ice melt and contributing to water resource challenges across South Asia. This tool demonstrates how hyperspectral satellite data (like Pixxel's) can enable large-scale monitoring of glacier contamination—critical for climate adaptation planning and environmental policy.

## Usage

```bash
python glacier_black_carbon_mapper.py
```

## Output Files

- `best_model.pth` - Trained U-Net weights
- `training_curves.png` - Loss progression
- `sample_predictions.png` - RGB/soot map comparisons
- `spectral_signatures.png` - Clean vs contaminated spectra
- `glacier_melt_map.png` - 256×256 scene with melt zones
- `histograms.png` - Distribution analysis
- `confusion_matrix.png` - Segmentation performance

## Requirements

- PyTorch, NumPy, Matplotlib, SciPy
