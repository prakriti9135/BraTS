"""
Unit tests for preprocessing, normalisation, and patch extraction.
"""

import unittest
import numpy as np
from src.preprocessing import (
    zscore_normalize_nonzero,
    stack_modalities,
    convert_to_binary_mask,
    preprocess_patient
)
from src.patch_extraction import extract_tumor_centered_patch, compute_crop_indices


class TestPreprocessing(unittest.TestCase):

    def test_zscore_normalize_nonzero(self):
        """Verify that non-zero voxels are normalized to zero mean and unit variance."""
        raw = np.zeros((50, 50, 50), dtype=np.float32)
        # Create non-zero brain region
        raw[10:40, 10:40, 10:40] = np.random.normal(loc=100.0, scale=25.0, size=(30, 30, 30))
        raw = np.clip(raw, 0, None)

        norm = zscore_normalize_nonzero(raw)

        # Background must remain exactly 0.0
        self.assertTrue(np.all(norm[raw == 0] == 0.0))

        # Non-zero voxels must have mean ~ 0 and std ~ 1
        nonzero_norm = norm[raw > 0]
        self.assertAlmostEqual(float(nonzero_norm.mean()), 0.0, places=3)
        self.assertAlmostEqual(float(nonzero_norm.std()), 1.0, places=3)

    def test_zscore_zero_std_handling(self):
        """Verify safe handling when non-zero voxels have zero variance."""
        flat_vol = np.zeros((20, 20, 20), dtype=np.float32)
        flat_vol[5:15, 5:15, 5:15] = 42.0

        norm = zscore_normalize_nonzero(flat_vol)
        self.assertFalse(np.any(np.isnan(norm)))
        self.assertFalse(np.any(np.isinf(norm)))

    def test_convert_to_binary_mask(self):
        """Verify multiclass BraTS labels (0, 1, 2, 4) map to binary {0.0, 1.0}."""
        seg = np.array([0, 1, 2, 4, 0, 1], dtype=np.int32)
        binary = convert_to_binary_mask(seg)
        expected = np.array([0.0, 1.0, 1.0, 1.0, 0.0, 1.0], dtype=np.float32)
        np.testing.assert_array_equal(binary, expected)

    def test_crop_indices_safe_boundaries(self):
        """Verify coordinate clipping does not exceed volume boundaries."""
        # Near start boundary
        start, end, pb, pa = compute_crop_indices(center_coord=10, volume_dim=240, patch_dim=128)
        self.assertEqual(start, 0)
        self.assertEqual(end, 128)

        # Near end boundary
        start, end, pb, pa = compute_crop_indices(center_coord=235, volume_dim=240, patch_dim=128)
        self.assertEqual(end, 240)
        self.assertEqual(start, 240 - 128)

    def test_patch_extraction_shapes(self):
        """Verify extracted patch shapes match (4, 128, 128, 128) and (128, 128, 128)."""
        mri = np.random.randn(4, 240, 240, 155).astype(np.float32)
        mask = np.zeros((240, 240, 155), dtype=np.float32)
        mask[100:120, 100:120, 70:90] = 1.0  # Synthetic tumor

        mri_patch, mask_patch = extract_tumor_centered_patch(mri, mask, patch_size=(128, 128, 128))
        self.assertEqual(mri_patch.shape, (4, 128, 128, 128))
        self.assertEqual(mask_patch.shape, (128, 128, 128))
        self.assertGreater(np.sum(mask_patch > 0), 0, "Tumor voxels must be retained in patch")


if __name__ == "__main__":
    unittest.main()
