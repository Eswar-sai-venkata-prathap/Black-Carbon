"""
U-Net architecture for hyperspectral soot concentration mapping.
"""

import torch
import torch.nn as nn
from .blocks import ConvBlock


class UNet(nn.Module):
    """
    Lightweight U-Net for dual-task soot mapping.
    
    Performs simultaneous:
    - Regression: Soot concentration prediction (ng/g)
    - Segmentation: High-soot region detection
    
    Architecture:
        - Input projection layer
        - 3-level encoder with max pooling
        - Bottleneck layer
        - 3-level decoder with skip connections
        - Dual output heads (concentration + segmentation)
    
    Args:
        in_channels: Number of spectral bands (default: 100)
        base_features: Base feature count (default: 32)
    """
    
    def __init__(self, in_channels: int = 100, base_features: int = 32):
        super().__init__()
        b = base_features
        
        # Input projection (reduce spectral bands to feature space)
        self.input_proj = nn.Sequential(
            nn.Conv2d(in_channels, b, kernel_size=1),
            nn.BatchNorm2d(b),
            nn.ReLU(inplace=True)
        )
        
        # Encoder path
        self.encoder1 = ConvBlock(b, b)
        self.encoder2 = ConvBlock(b, b * 2)
        self.encoder3 = ConvBlock(b * 2, b * 4)
        
        # Bottleneck
        self.bottleneck = ConvBlock(b * 4, b * 8)
        
        # Decoder path with upsampling and skip connections
        self.up3 = nn.ConvTranspose2d(b * 8, b * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(b * 8, b * 4)
        
        self.up2 = nn.ConvTranspose2d(b * 4, b * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(b * 4, b * 2)
        
        self.up1 = nn.ConvTranspose2d(b * 2, b, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(b * 2, b)
        
        # Output heads
        self.concentration_head = nn.Conv2d(b, 1, kernel_size=1)
        self.segmentation_head = nn.Conv2d(b, 1, kernel_size=1)
        
        # Pooling
        self.pool = nn.MaxPool2d(2)
    
    def forward(self, x):
        # Input projection
        x = self.input_proj(x)
        
        # Encoder with skip connections
        e1 = self.encoder1(x)
        e2 = self.encoder2(self.pool(e1))
        e3 = self.encoder3(self.pool(e2))
        
        # Bottleneck
        b = self.bottleneck(self.pool(e3))
        
        # Decoder with skip connections
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        
        # Dual outputs
        concentration = self.concentration_head(d1)
        segmentation = torch.sigmoid(self.segmentation_head(d1))
        
        return concentration, segmentation
