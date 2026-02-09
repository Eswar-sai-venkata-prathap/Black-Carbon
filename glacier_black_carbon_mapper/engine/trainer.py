"""
Training engine for the soot mapping model.
"""

import torch
from torch.utils.data import DataLoader
from typing import Tuple, List, Optional
import os


def train_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    loss_fn: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: str
) -> float:
    """
    Run one training epoch.
    
    Args:
        model: The neural network model
        loader: Training data loader
        loss_fn: Loss function
        optimizer: Optimizer
        device: Device to train on
        
    Returns:
        Average training loss for the epoch
    """
    model.train()
    total_loss = 0.0
    
    for patches, soot, mask in loader:
        patches = patches.to(device)
        soot = soot.to(device)
        mask = mask.to(device)
        
        optimizer.zero_grad()
        pred_conc, pred_seg = model(patches)
        loss = loss_fn(pred_conc, pred_seg, soot, mask)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(loader)


def validate(
    model: torch.nn.Module,
    loader: DataLoader,
    loss_fn: torch.nn.Module,
    device: str
) -> float:
    """
    Run validation.
    
    Args:
        model: The neural network model
        loader: Validation data loader
        loss_fn: Loss function
        device: Device to run on
        
    Returns:
        Average validation loss
    """
    model.eval()
    total_loss = 0.0
    
    with torch.no_grad():
        for patches, soot, mask in loader:
            patches = patches.to(device)
            soot = soot.to(device)
            mask = mask.to(device)
            
            pred_conc, pred_seg = model(patches)
            loss = loss_fn(pred_conc, pred_seg, soot, mask)
            total_loss += loss.item()
    
    return total_loss / len(loader)


def run_training(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    loss_fn: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: str,
    epochs: int,
    patience: int,
    checkpoint_path: str = "checkpoints/best_model.pth"
) -> Tuple[List[float], List[float], int]:
    """
    Run the full training loop with early stopping.
    
    Args:
        model: The neural network model
        train_loader: Training data loader
        val_loader: Validation data loader
        loss_fn: Loss function
        optimizer: Optimizer
        device: Device to train on
        epochs: Maximum number of epochs
        patience: Early stopping patience
        checkpoint_path: Path to save best model
        
    Returns:
        Tuple of (train_losses, val_losses, best_epoch)
    """
    train_losses: List[float] = []
    val_losses: List[float] = []
    best_val_loss = float('inf')
    best_epoch = 0
    patience_counter = 0
    
    # Ensure checkpoint directory exists
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    
    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss = validate(model, val_loader, loss_fn, device)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        
        # Check for improvement
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            patience_counter += 1
        
        print(f"Epoch {epoch:2d}/{epochs} | Train: {train_loss:.4f} | "
              f"Val: {val_loss:.4f} | Best: {best_val_loss:.4f} (E{best_epoch})")
        
        # Early stopping
        if patience_counter >= patience:
            print(f"\nEarly stopping triggered at epoch {epoch}")
            break
    
    # Load best model
    model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
    print(f"\nLoaded best model from epoch {best_epoch}")
    
    return train_losses, val_losses, best_epoch
