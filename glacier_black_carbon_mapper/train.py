"""
Glacier Black Carbon Mapper - Main Training Script
===================================================
Fast, optimized PyTorch project for soot concentration mapping on Himalayan glaciers.
Target: Pixxel hyperspectral satellites.

Run with: python train.py
"""

import warnings
import numpy as np
from torch.utils.data import DataLoader
import torch

# Local imports
from config import CONFIG, get_device, set_seed
from dataset import GlacierDataset
from models import UNet, Loss
from engine import run_training, evaluate_model, print_results
from utils import clean_snow_spectrum, melt_rate
from visualization import (
    plot_curves,
    plot_samples,
    plot_spectra,
    plot_glacier,
    plot_hists,
    plot_cm,
)

warnings.filterwarnings('ignore')


def main():
    """Main execution function."""
    print("=" * 70)
    print("GLACIER BLACK CARBON MAPPER WITH HYPERSPECTRAL CNN")
    print("Himalayan Climate Change Monitoring - Pixxel Satellite Application")
    print("=" * 70)
    
    # Setup
    set_seed(42)
    device = get_device()
    print(f"Device: {device}")
    
    # Create wavelength array and clean spectrum
    wavelengths = np.linspace(
        CONFIG['wavelength_start'],
        CONFIG['wavelength_end'],
        CONFIG['num_bands']
    ).astype(np.float32)
    clean_spec = clean_snow_spectrum(wavelengths)
    
    # [1/5] Data Generation
    print("\n[1/5] GENERATING SYNTHETIC DATA")
    print("-" * 40)
    
    wl_range = (CONFIG['wavelength_start'], CONFIG['wavelength_end'])
    
    train_ds = GlacierDataset(
        num_patches=CONFIG['train_size'],
        patch_size=CONFIG['patch_size'],
        num_bands=CONFIG['num_bands'],
        wl_range=wl_range,
        max_soot=CONFIG['max_soot'],
        high_soot_thresh=CONFIG['high_soot_thresh'],
        seed=0
    )
    
    val_ds = GlacierDataset(
        num_patches=CONFIG['val_size'],
        patch_size=CONFIG['patch_size'],
        num_bands=CONFIG['num_bands'],
        wl_range=wl_range,
        max_soot=CONFIG['max_soot'],
        high_soot_thresh=CONFIG['high_soot_thresh'],
        seed=1000
    )
    
    test_ds = GlacierDataset(
        num_patches=CONFIG['test_size'],
        patch_size=CONFIG['patch_size'],
        num_bands=CONFIG['num_bands'],
        wl_range=wl_range,
        max_soot=CONFIG['max_soot'],
        high_soot_thresh=CONFIG['high_soot_thresh'],
        seed=2000
    )
    
    train_loader = DataLoader(train_ds, batch_size=CONFIG['batch_size'], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=CONFIG['batch_size'])
    test_loader = DataLoader(test_ds, batch_size=CONFIG['batch_size'])
    
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
    
    # [2/5] Model Initialization
    print("\n[2/5] INITIALIZING U-NET MODEL")
    print("-" * 40)
    
    model = UNet(in_channels=CONFIG['num_bands']).to(device)
    loss_fn = Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG['lr'])
    
    params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {params:,}")
    
    # [3/5] Training
    print("\n[3/5] TRAINING MODEL")
    print("-" * 40)
    
    train_losses, val_losses, best_epoch = run_training(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        device=device,
        epochs=CONFIG['epochs'],
        patience=CONFIG['patience'],
        checkpoint_path="checkpoints/best_model.pth"
    )
    
    # [4/5] Evaluation
    print("\n[4/5] EVALUATING MODEL")
    print("-" * 40)
    
    metrics = evaluate_model(model, test_loader, device, melt_rate)
    print_results(metrics)
    
    # [5/5] Visualizations
    print("\n[5/5] GENERATING VISUALIZATIONS")
    print("-" * 40)
    
    plot_curves(train_losses, val_losses, 'training_curves.png')
    plot_samples(model, test_ds, device, wavelengths, 'sample_predictions.png')
    plot_spectra(train_ds, wavelengths, 'spectral_signatures.png')
    plot_glacier(
        model, device, wavelengths, clean_spec,
        CONFIG['patch_size'], CONFIG['max_soot'],
        'glacier_melt_map.png'
    )
    plot_hists(metrics, 'histograms.png')
    plot_cm(metrics, 'confusion_matrix.png')
    
    # Summary
    print("\n" + "=" * 70)
    print("ALL TASKS COMPLETE!")
    print("=" * 70)
    print("\nGenerated files:")
    print("  - checkpoints/best_model.pth (trained model weights)")
    print("  - training_curves.png")
    print("  - sample_predictions.png")
    print("  - spectral_signatures.png")
    print("  - glacier_melt_map.png")
    print("  - histograms.png")
    print("  - confusion_matrix.png")
    print("\nThis model is ready for deployment with Pixxel hyperspectral satellites")
    print("for monitoring black carbon contamination on Himalayan glaciers.")
    print("=" * 70)


if __name__ == "__main__":
    main()
