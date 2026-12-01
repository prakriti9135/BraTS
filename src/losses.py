"""
Loss functions for 3D Brain Tumor Segmentation.
Implements Dice Loss, BCEWithLogitsLoss, and CombinedDiceBCELoss.
Specifically addresses class imbalance inherent to volumetric medical imaging.
"""

from typing import Tuple, Dict
import torch
import torch.nn as nn
from config import DICE_SMOOTH


class DiceLoss(nn.Module):
    """
    Volumetric Dice Loss for binary segmentation.
    Operates on raw logits and computes soft Dice coefficient across spatial dimensions.

    Formula:
        DSC = (2 * |P * G| + smooth) / (|P| + |G| + smooth)
        Dice Loss = 1 - DSC

    Why Dice Loss?
        In MRI brain scans, tumor voxels typically occupy less than 2-5% of the total volume.
        Standard cross-entropy alone suffers severe class imbalance, biasing predictions towards
        the background. Dice loss directly maximizes spatial overlap independent of background size.
    """

    def __init__(self, smooth: float = DICE_SMOOTH):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: Predicted raw logits of shape (B, 1, D, H, W).
            targets: Ground-truth binary masks of shape (B, 1, D, H, W).

        Returns:
            Scalar Dice loss tensor.
        """
        probs = torch.sigmoid(logits)

        # Flatten batch and spatial dimensions: (B, num_voxels)
        b_size = logits.shape[0]
        probs_flat = probs.view(b_size, -1)
        targets_flat = targets.view(b_size, -1)

        intersection = (probs_flat * targets_flat).sum(dim=1)
        cardinality = probs_flat.sum(dim=1) + targets_flat.sum(dim=1)

        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        dice_loss = 1.0 - dice.mean()
        return dice_loss


class CombinedDiceBCELoss(nn.Module):
    """
    Combined Loss = alpha * Dice Loss + beta * BCEWithLogitsLoss.

    Combines the global overlap optimization of Dice Loss with the smooth,
    pixel-wise cross-entropy gradient landscape of Binary Cross-Entropy.
    """

    def __init__(
        self,
        dice_weight: float = 1.0,
        bce_weight: float = 1.0,
        smooth: float = DICE_SMOOTH
    ):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.dice_loss = DiceLoss(smooth=smooth)
        self.bce_loss = nn.BCEWithLogitsLoss()

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            logits: Raw logits (B, 1, D, H, W).
            targets: Binary ground truth (B, 1, D, H, W).

        Returns:
            Tuple of (total_loss, dice_loss_val, bce_loss_val).
        """
        if logits.shape != targets.shape:
            raise ValueError(
                f"[Loss Error] Shape mismatch: logits {logits.shape} vs targets {targets.shape}"
            )

        dice_val = self.dice_loss(logits, targets)
        bce_val = self.bce_loss(logits, targets)

        total_loss = (self.dice_weight * dice_val) + (self.bce_weight * bce_val)
        return total_loss, dice_val, bce_val
