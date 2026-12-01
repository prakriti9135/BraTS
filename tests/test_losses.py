"""
Unit tests for DiceLoss, BCEWithLogitsLoss, and CombinedDiceBCELoss.
"""

import unittest
import torch
from src.losses import DiceLoss, CombinedDiceBCELoss


class TestLosses(unittest.TestCase):

    def test_dice_loss_perfect_prediction(self):
        """Dice loss should approach 0.0 when predictions perfectly match targets."""
        loss_fn = DiceLoss()
        # Large positive logits -> sigmoid(logits) ~ 1.0
        logits = torch.ones(1, 1, 16, 16, 16) * 20.0
        targets = torch.ones(1, 1, 16, 16, 16)
        loss = loss_fn(logits, targets)
        self.assertAlmostEqual(loss.item(), 0.0, places=3)

    def test_dice_loss_total_mismatch(self):
        """Dice loss should approach 1.0 when predictions and targets are disjoint."""
        loss_fn = DiceLoss()
        logits = torch.ones(1, 1, 16, 16, 16) * (-20.0)  # sigmoid ~ 0.0
        targets = torch.ones(1, 1, 16, 16, 16)
        loss = loss_fn(logits, targets)
        self.assertAlmostEqual(loss.item(), 1.0, places=3)

    def test_combined_loss_backward(self):
        """Verify that gradients propagate cleanly through combined Dice + BCE loss."""
        loss_fn = CombinedDiceBCELoss()
        logits = torch.randn(2, 1, 16, 16, 16, requires_grad=True)
        targets = torch.randint(0, 2, (2, 1, 16, 16, 16)).float()

        total_loss, d_loss, b_loss = loss_fn(logits, targets)
        total_loss.backward()

        self.assertIsNotNone(logits.grad)
        self.assertFalse(torch.isnan(logits.grad).any())
        self.assertFalse(torch.isinf(logits.grad).any())


if __name__ == "__main__":
    unittest.main()
