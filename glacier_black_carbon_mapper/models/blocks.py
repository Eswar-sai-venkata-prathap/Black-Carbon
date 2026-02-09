"""
Convolutional building blocks for neural network architectures.
"""

import torch.nn as nn


class ConvBlock(nn.Module):
    """
    Basic convolutional block with Conv2d + BatchNorm + ReLU.
    
    Used as a building block for encoder and decoder paths in U-Net.
    
    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
    """
    
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.conv(x)
