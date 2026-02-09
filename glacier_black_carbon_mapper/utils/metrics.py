"""
Evaluation metrics for model performance assessment.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader
from typing import Dict, Any, Callable


def compute_metrics(
    model: torch.nn.Module,
    loader: DataLoader,
    device: str,
    melt_rate_fn: Callable[[np.ndarray], np.ndarray]
) -> Dict[str, Any]:
    """
    Compute comprehensive evaluation metrics for the model.
    
    Evaluates both regression (soot concentration) and segmentation
    (high-soot regions) performance.
    
    Args:
        model: Trained PyTorch model
        loader: DataLoader with test data
        device: Device to run inference on
        melt_rate_fn: Function to compute melt rate from soot values
        
    Returns:
        Dict containing:
            - mae: Mean Absolute Error (ng/g)
            - rmse: Root Mean Squared Error (ng/g)
            - iou: Intersection over Union for segmentation
            - dice: Dice coefficient for segmentation
            - avg_melt: Average predicted melt rate (mm/day)
            - tc, pc: True/predicted concentrations
            - ts, ps, ps_b: True/predicted segmentation masks
            - mr: Melt rate array
    """
    model.eval()
    tc_all, pc_all, ts_all, ps_all = [], [], [], []
    
    with torch.no_grad():
        for patches, soot, mask in loader:
            pred_conc, pred_seg = model(patches.to(device))
            
            tc_all.append(soot.numpy())
            pc_all.append(pred_conc.cpu().numpy())
            ts_all.append(mask.numpy())
            ps_all.append(pred_seg.cpu().numpy())
    
    # Concatenate all batches
    tc = np.concatenate(tc_all)
    pc = np.concatenate(pc_all)
    ts = np.concatenate(ts_all)
    ps = np.concatenate(ps_all)
    
    # Binarize segmentation predictions
    ps_b = (ps > 0.5).astype(np.float32)
    
    # Regression metrics
    mae = np.mean(np.abs(tc - pc))
    rmse = np.sqrt(np.mean((tc - pc) ** 2))
    
    # Segmentation metrics
    intersection = np.sum(ts * ps_b)
    union = np.sum(ts) + np.sum(ps_b) - intersection
    iou = intersection / (union + 1e-8)
    dice = 2 * intersection / (np.sum(ts) + np.sum(ps_b) + 1e-8)
    
    # Melt rate estimation
    mr = melt_rate_fn(pc.flatten())
    
    return {
        'mae': mae,
        'rmse': rmse,
        'iou': iou,
        'dice': dice,
        'avg_melt': np.mean(mr),
        'tc': tc,
        'pc': pc,
        'ts': ts,
        'ps': ps,
        'ps_b': ps_b,
        'mr': mr,
    }
