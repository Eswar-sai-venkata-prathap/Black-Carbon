"""
Evaluation engine for the soot mapping model.
"""

import torch
from torch.utils.data import DataLoader
from typing import Dict, Any, Callable

from utils.metrics import compute_metrics


def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: str,
    melt_rate_fn: Callable
) -> Dict[str, Any]:
    """
    Evaluate model on test data.
    
    Args:
        model: Trained model
        loader: Test data loader
        device: Device to run on
        melt_rate_fn: Function to compute melt rate
        
    Returns:
        Dictionary with evaluation metrics
    """
    return compute_metrics(model, loader, device, melt_rate_fn)


def print_results(metrics: Dict[str, Any]) -> None:
    """
    Print formatted evaluation results.
    
    Args:
        metrics: Dictionary of computed metrics
    """
    print("\n" + "=" * 50)
    print("TEST SET RESULTS")
    print("=" * 50)
    
    print(f"\nConcentration Regression:")
    print(f"  MAE:  {metrics['mae']:.2f} ng/g")
    print(f"  RMSE: {metrics['rmse']:.2f} ng/g")
    
    print(f"\nHigh-Soot Segmentation (threshold = 150 ng/g):")
    print(f"  IoU:  {metrics['iou']:.4f}")
    print(f"  Dice: {metrics['dice']:.4f}")
    
    print(f"\nMelt Acceleration Estimation:")
    print(f"  Average Predicted Melt Rate: {metrics['avg_melt']:.2f} mm/day")
    
    print("=" * 50)
