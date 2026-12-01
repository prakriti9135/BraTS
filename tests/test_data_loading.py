"""
Unit tests for data loading and patient discovery.
"""

import unittest
from pathlib import Path
from src.data_loader import discover_patients, load_nifti_file, load_patient_raw_data
from config import DATASET_DIR, MODALITIES


class TestDataLoading(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.patients = discover_patients(DATASET_DIR)

    def test_patient_discovery(self):
        """Verify that patient discovery finds valid patient directories."""
        self.assertGreater(len(self.patients), 0, "No patients discovered!")
        first_patient = self.patients[0]
        self.assertIn("patient_id", first_patient)
        for mod in MODALITIES:
            self.assertIn(mod, first_patient)
            self.assertTrue(Path(first_patient[mod]).exists(), f"Missing file for {mod}")
        self.assertIn("seg", first_patient)
        self.assertTrue(Path(first_patient["seg"]).exists(), "Missing segmentation mask file")

    def test_nifti_loading(self):
        """Verify NIfTI volume, affine, and header loading."""
        first_patient = self.patients[0]
        t1_path = first_patient["t1"]
        data, affine, header = load_nifti_file(t1_path)
        self.assertEqual(len(data.shape), 3, "MRI volume must be 3-dimensional")
        self.assertEqual(affine.shape, (4, 4), "Affine matrix must be 4x4")

    def test_patient_raw_modalities(self):
        """Verify that all modalities have matching spatial dimensions."""
        first_patient = self.patients[0]
        modalities_dict, seg_data, affine = load_patient_raw_data(first_patient)
        ref_shape = modalities_dict["t1"].shape
        for mod in MODALITIES:
            self.assertEqual(modalities_dict[mod].shape, ref_shape, f"{mod} shape does not match T1")
        self.assertEqual(seg_data.shape, ref_shape, "Segmentation shape does not match MRI modalities")


if __name__ == "__main__":
    unittest.main()
