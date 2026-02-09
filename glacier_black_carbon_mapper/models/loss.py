"""
Loss functions for dual-task soot mapping model.
"""

import torch
import torch.nn as nn


class Loss(nn.Module):
    """
    Combined loss for dual-task learning.
    
    Combines:
    - MSE loss for concentration regression
    - BCE loss for segmentation (weighted at 0.5)
    
    The weighting balances the two tasks during training.
    """
    
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
        self.bce = nn.BCELoss()
    
    def forward(
        self,
        pred_conc: torch.Tensor,
        pred_seg: torch.Tensor,
        true_conc: torch.Tensor,
        true_seg: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute combined loss.
        
        Args:
            pred_conc: Predicted concentration map
            pred_seg: Predicted segmentation mask (sigmoid activated)
            true_conc: Ground truth concentration
            true_seg: Ground truth segmentation mask
            
        Returns:
            Combined loss value
        """
        return self.mse(pred_conc, true_conc) + 0.5 * self.bce(pred_seg, true_seg)
