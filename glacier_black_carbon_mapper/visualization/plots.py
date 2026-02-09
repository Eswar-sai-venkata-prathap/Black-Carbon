"""
Plotting utilities for glacier black carbon analysis.
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
from typing import List, Dict, Any

from visualization.rgb import rgb_comp
from utils.spectral import clean_snow_spectrum, apply_soot
from utils.noise import perlin_noise
from utils.melt import melt_rate


def plot_curves(train_losses: List[float], val_losses: List[float], path: str) -> None:
    """
    Plot training and validation loss curves.
    
    Args:
        train_losses: List of training losses per epoch
        val_losses: List of validation losses per epoch
        path: Output file path
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    epochs = range(1, len(train_losses) + 1)
    
    ax.plot(epochs, train_losses, 'b-', lw=2, label='Training Loss')
    ax.plot(epochs, val_losses, 'r-', lw=2, label='Validation Loss')
    
    best = np.argmin(val_losses) + 1
    ax.axvline(best, color='g', ls='--', label=f'Best Epoch ({best})')
    
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training Progress', fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    print(f"Saved: {path}")
    plt.show()


def plot_samples(
    model: torch.nn.Module,
    dataset,
    device: str,
    wavelengths: np.ndarray,
    path: str
) -> None:
    """
    Plot sample predictions showing RGB, true soot, predicted soot, and masks.
    
    Args:
        model: Trained model
        dataset: Test dataset
        device: Device to run inference on
        wavelengths: Wavelength array
        path: Output file path
    """
    model.eval()
    fig, axes = plt.subplots(3, 4, figsize=(14, 10))
    fig.suptitle('Sample Predictions: RGB | True Soot | Predicted Soot | Mask',
                 fontsize=12, fontweight='bold')
    
    # Select samples from start, middle, and end of dataset
    indices = [0, len(dataset) // 2, len(dataset) - 1]
    
    for row, idx in enumerate(indices):
        patch, soot, mask = dataset[idx]
        
        with torch.no_grad():
            pred_conc, pred_seg = model(patch.unsqueeze(0).to(device))
        
        pred_conc = pred_conc.cpu().numpy()[0, 0]
        pred_seg = pred_seg.cpu().numpy()[0, 0]
        
        # RGB composite
        axes[row, 0].imshow(rgb_comp(patch.numpy(), wavelengths))
        axes[row, 0].set_title('RGB')
        axes[row, 0].axis('off')
        
        # True soot
        im1 = axes[row, 1].imshow(soot[0].numpy(), cmap='hot', vmin=0, vmax=500)
        axes[row, 1].set_title('True Soot (ng/g)')
        axes[row, 1].axis('off')
        plt.colorbar(im1, ax=axes[row, 1], fraction=0.046)
        
        # Predicted soot
        im2 = axes[row, 2].imshow(pred_conc, cmap='hot', vmin=0, vmax=500)
        axes[row, 2].set_title('Predicted')
        axes[row, 2].axis('off')
        plt.colorbar(im2, ax=axes[row, 2], fraction=0.046)
        
        # Mask overlay (Red=True, Green=Predicted)
        mask_overlay = np.stack([mask[0].numpy(), pred_seg, np.zeros_like(pred_seg)], axis=-1)
        axes[row, 3].imshow(mask_overlay)
        axes[row, 3].set_title('Mask R=T,G=P')
        axes[row, 3].axis('off')
    
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    print(f"Saved: {path}")
    plt.show()


def plot_spectra(dataset, wavelengths: np.ndarray, path: str) -> None:
    """
    Plot spectral signatures of clean vs soot-contaminated snow.
    
    Args:
        dataset: Dataset to extract spectra from
        wavelengths: Wavelength array
        path: Output file path
    """
    clean_spectra, high_soot_spectra = [], []
    
    for i in range(min(50, len(dataset))):
        patch, soot, _ = dataset[i]
        patch = patch.numpy()
        soot = soot[0].numpy()
        
        if np.any(soot < 30):
            clean_spectra.append(patch[:, soot < 30].mean(axis=1))
        if np.any(soot >= 150):
            high_soot_spectra.append(patch[:, soot >= 150].mean(axis=1))
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    if clean_spectra:
        ax.plot(wavelengths, np.mean(clean_spectra, axis=0), 'b-', lw=2,
                label='Clean Snow (<30 ng/g)')
    if high_soot_spectra:
        ax.plot(wavelengths, np.mean(high_soot_spectra, axis=0), 'r-', lw=2,
                label='High Soot (≥150 ng/g)')
    
    ax.axvspan(400, 700, alpha=0.1, color='red', label='Soot absorption region')
    ax.set_xlabel('Wavelength (nm)')
    ax.set_ylabel('Reflectance')
    ax.set_title('Spectral Signatures: Clean vs Soot-Contaminated Snow', fontweight='bold')
    ax.legend()
    ax.set_xlim(400, 2500)
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    print(f"Saved: {path}")
    plt.show()


def plot_glacier(
    model: torch.nn.Module,
    device: str,
    wavelengths: np.ndarray,
    clean_spectrum: np.ndarray,
    patch_size: int,
    max_soot: float,
    path: str
) -> None:
    """
    Generate and visualize a synthetic glacier scene with melt prediction.
    
    Args:
        model: Trained model
        device: Device to run inference on
        wavelengths: Wavelength array
        clean_spectrum: Clean snow spectrum
        patch_size: Model patch size
        max_soot: Maximum soot concentration
        path: Output file path
    """
    model.eval()
    scene_size = 128
    
    # Generate synthetic glacier scene
    soot = perlin_noise((scene_size, scene_size), scale=12, octaves=3) * max_soot
    soot *= 0.5 + 0.5 * np.linspace(0, 1, scene_size).reshape(-1, 1)
    
    scene = apply_soot(clean_spectrum, wavelengths, soot.astype(np.float32), max_soot)
    scene += np.random.normal(0, 0.02, scene.shape).astype(np.float32)
    scene = np.clip(scene, 0, 1)
    
    # Process in patches
    pred = np.zeros((scene_size, scene_size), dtype=np.float32)
    for pi in range(0, scene_size, patch_size):
        for pj in range(0, scene_size, patch_size):
            patch = scene[:, pi:pi + patch_size, pj:pj + patch_size]
            with torch.no_grad():
                pred_conc, _ = model(torch.from_numpy(patch).unsqueeze(0).to(device))
            pred[pi:pi + patch_size, pj:pj + patch_size] = pred_conc.cpu().numpy()[0, 0]
    
    # Calculate melt rate
    mlt = melt_rate(pred)
    
    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    fig.suptitle('Himalayan Glacier Scene (128×128) - Black Carbon & Melt Prediction',
                 fontsize=14, fontweight='bold')
    
    axes[0, 0].imshow(rgb_comp(scene, wavelengths))
    axes[0, 0].set_title('RGB Composite')
    axes[0, 0].axis('off')
    
    im1 = axes[0, 1].imshow(soot, cmap='hot', vmin=0, vmax=500)
    axes[0, 1].set_title('True Soot (ng/g)')
    axes[0, 1].axis('off')
    plt.colorbar(im1, ax=axes[0, 1])
    
    im2 = axes[1, 0].imshow(pred, cmap='hot', vmin=0, vmax=500)
    axes[1, 0].set_title('Predicted Soot (ng/g)')
    axes[1, 0].axis('off')
    plt.colorbar(im2, ax=axes[1, 0])
    
    im3 = axes[1, 1].imshow(mlt, cmap='YlOrRd')
    axes[1, 1].set_title('Melt Rate (mm/day)')
    axes[1, 1].axis('off')
    plt.colorbar(im3, ax=axes[1, 1])
    
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    print(f"Saved: {path}")
    plt.show()


def plot_hists(metrics: Dict[str, Any], path: str) -> None:
    """
    Plot histograms for soot distribution, melt rate, and prediction error.
    
    Args:
        metrics: Dictionary of computed metrics
        path: Output file path
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    
    # Soot distribution
    axes[0].hist(metrics['tc'].flatten(), 40, alpha=0.7, label='True', color='blue')
    axes[0].hist(metrics['pc'].flatten(), 40, alpha=0.7, label='Predicted', color='red')
    axes[0].set_xlabel('Soot (ng/g)')
    axes[0].legend()
    axes[0].set_title('Soot Distribution', fontweight='bold')
    
    # Melt rate
    axes[1].hist(metrics['mr'], 40, color='orange')
    axes[1].axvline(metrics['avg_melt'], color='r', ls='--', lw=2,
                   label=f"Mean: {metrics['avg_melt']:.2f} mm/day")
    axes[1].set_xlabel('Melt Rate (mm/day)')
    axes[1].legend()
    axes[1].set_title('Melt Acceleration', fontweight='bold')
    
    # Error distribution
    error = metrics['tc'].flatten() - metrics['pc'].flatten()
    axes[2].hist(error, 40, color='green')
    axes[2].axvline(0, color='r', ls='--')
    axes[2].set_xlabel('Prediction Error (ng/g)')
    axes[2].set_title('Error Distribution', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    print(f"Saved: {path}")
    plt.show()


def plot_cm(metrics: Dict[str, Any], path: str) -> None:
    """
    Plot confusion matrix for segmentation.
    
    Args:
        metrics: Dictionary of computed metrics
        path: Output file path
    """
    ts = metrics['ts'].flatten()
    ps = metrics['ps_b'].flatten()
    
    # Compute confusion matrix components
    tp = np.sum((ts == 1) & (ps == 1))
    tn = np.sum((ts == 0) & (ps == 0))
    fp = np.sum((ts == 0) & (ps == 1))
    fn = np.sum((ts == 1) & (ps == 0))
    
    cm = np.array([[tn, fp], [fn, tp]])
    cm_normalized = cm / (cm.sum(axis=1, keepdims=True) + 1e-8)
    
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.imshow(cm_normalized, cmap='Blues')
    
    for i in range(2):
        for j in range(2):
            text_color = 'white' if cm_normalized[i, j] > 0.5 else 'black'
            ax.text(j, i, f'{cm[i, j]:,.0f}\n({cm_normalized[i, j]:.1%})',
                   ha='center', va='center', fontsize=12, color=text_color)
    
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(['Low Soot', 'High Soot'])
    ax.set_yticklabels(['Low Soot', 'High Soot'])
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title('Segmentation Confusion Matrix', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    print(f"Saved: {path}")
    plt.show()
