"""
3D U-Net Architecture for Volumetric Brain Tumor Segmentation.
Implements the exact multi-resolution encoder-decoder structure specified in the project requirements:
- Input channels: 4 (T1, T1ce, T2, FLAIR)
- Output channels: 1 (Whole tumor raw logits)
- InstanceNorm3d and LeakyReLU activations
- Skip connections via feature map concatenation
"""

from typing import Tuple
import torch
import torch.nn as nn
from config import IN_CHANNELS, OUT_CHANNELS, LEAKY_RELU_SLOPE


class ConvBlock3D(nn.Module):
    """
    Dual 3D Convolution block:
    [Conv3d -> InstanceNorm3d -> LeakyReLU] x 2
    Preserves spatial dimensions via padding=1.
    """

    def __init__(self, in_channels: int, out_channels: int, slope: float = LEAKY_RELU_SLOPE):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(negative_slope=slope, inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(negative_slope=slope, inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet3D(nn.Module):
    """
    3D U-Net for volumetric medical image segmentation.

    Encoder:
        Block 1: 4   -> 32  (128x128x128)
        Pool 1:  Max-pool 2x2x2 (64x64x64)
        Block 2: 32  -> 64  (64x64x64)
        Pool 2:  Max-pool 2x2x2 (32x32x32)
        Block 3: 64  -> 128 (32x32x32)
        Pool 3:  Max-pool 2x2x2 (16x16x16)

    Bottleneck:
        Block:   128 -> 256 (16x16x16)

    Decoder:
        Up 1:    256 -> 128 (ConvTranspose3d, 32x32x32)
        Cat 1:   Concat with Enc 3 (128 + 128 = 256) -> ConvBlock -> 128
        Up 2:    128 -> 64  (ConvTranspose3d, 64x64x64)
        Cat 2:   Concat with Enc 2 (64 + 64 = 128)   -> ConvBlock -> 64
        Up 3:    64  -> 32  (ConvTranspose3d, 128x128x128)
        Cat 3:   Concat with Enc 1 (32 + 32 = 64)    -> ConvBlock -> 32

    Output:
        1x1x1 Conv3d: 32 -> 1 (Raw logits, 128x128x128)
    """

    def __init__(
        self,
        in_channels: int = IN_CHANNELS,
        out_channels: int = OUT_CHANNELS,
        slope: float = LEAKY_RELU_SLOPE
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # Encoder
        self.enc1 = ConvBlock3D(in_channels, 32, slope=slope)
        self.pool1 = nn.MaxPool3d(kernel_size=2, stride=2)

        self.enc2 = ConvBlock3D(32, 64, slope=slope)
        self.pool2 = nn.MaxPool3d(kernel_size=2, stride=2)

        self.enc3 = ConvBlock3D(64, 128, slope=slope)
        self.pool3 = nn.MaxPool3d(kernel_size=2, stride=2)

        # Bottleneck
        self.bottleneck = ConvBlock3D(128, 256, slope=slope)

        # Decoder
        self.upconv3 = nn.ConvTranspose3d(256, 128, kernel_size=2, stride=2)
        self.dec3 = ConvBlock3D(256, 128, slope=slope)  # 128 (skip) + 128 (up) = 256

        self.upconv2 = nn.ConvTranspose3d(128, 64, kernel_size=2, stride=2)
        self.dec2 = ConvBlock3D(128, 64, slope=slope)   # 64 (skip) + 64 (up) = 128

        self.upconv1 = nn.ConvTranspose3d(64, 32, kernel_size=2, stride=2)
        self.dec1 = ConvBlock3D(64, 32, slope=slope)     # 32 (skip) + 32 (up) = 64

        # Output head (1x1x1 convolution producing raw logits)
        self.final_conv = nn.Conv3d(32, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (B, 4, D, H, W).

        Returns:
            logits: Tensor of shape (B, 1, D, H, W).
        """
        # Encoder passes with skip connection preservation
        e1 = self.enc1(x)              # (B, 32, 128, 128, 128)
        p1 = self.pool1(e1)            # (B, 32, 64, 64, 64)

        e2 = self.enc2(p1)             # (B, 64, 64, 64, 64)
        p2 = self.pool2(e2)            # (B, 64, 32, 32, 32)

        e3 = self.enc3(p2)             # (B, 128, 32, 32, 32)
        p3 = self.pool3(e3)            # (B, 128, 16, 16, 16)

        # Bottleneck
        b = self.bottleneck(p3)        # (B, 256, 16, 16, 16)

        # Decoder passes with skip concatenation
        u3 = self.upconv3(b)           # (B, 128, 32, 32, 32)
        d3 = self.dec3(torch.cat([u3, e3], dim=1))  # (B, 128, 32, 32, 32)

        u2 = self.upconv2(d3)          # (B, 64, 64, 64, 64)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))  # (B, 64, 64, 64, 64)

        u1 = self.upconv1(d2)          # (B, 32, 128, 128, 128)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))  # (B, 32, 128, 128, 128)

        logits = self.final_conv(d1)   # (B, 1, 128, 128, 128)
        return logits

    def count_parameters(self) -> int:
        """Calculate total number of trainable model parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def summary(self) -> str:
        """Return formatted architectural summary with parameter counts."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = self.count_parameters()
        return (
            f"========================================================\n"
            f"3D U-Net Model Summary:\n"
            f"  - Input Channels:      {self.in_channels}\n"
            f"  - Output Channels:     {self.out_channels} (Binary Raw Logits)\n"
            f"  - Encoder Channels:    [32, 64, 128]\n"
            f"  - Bottleneck Channels: 256\n"
            f"  - Decoder Channels:    [128, 64, 32]\n"
            f"  - Normalisation:       InstanceNorm3d\n"
            f"  - Activation:          LeakyReLU(0.01)\n"
            f"  - Total Parameters:    {total_params:,}\n"
            f"  - Trainable Parameters:{trainable_params:,}\n"
            f"========================================================"
        )
