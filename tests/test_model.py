"""
Unit tests for 3D U-Net model architecture.
"""

import unittest
import torch
from src.model import UNet3D


class TestModel(unittest.TestCase):

    def test_model_initialization(self):
        """Verify UNet3D channels and parameter count."""
        model = UNet3D(in_channels=4, out_channels=1)
        self.assertEqual(model.in_channels, 4)
        self.assertEqual(model.out_channels, 1)
        params = model.count_parameters()
        self.assertGreater(params, 5_000_000, "Parameter count expected to be ~5.6M")

    def test_forward_pass_shape(self):
        """Verify output tensor preserves spatial dimensions and produces single channel."""
        model = UNet3D(in_channels=4, out_channels=1)
        model.eval()
        # Test on small 3D volume (16x16x16) to verify down/upsampling logic rapidly
        x = torch.randn(1, 4, 32, 32, 32)
        with torch.no_grad():
            out = model(x)
        self.assertEqual(out.shape, (1, 1, 32, 32, 32))


if __name__ == "__main__":
    unittest.main()
