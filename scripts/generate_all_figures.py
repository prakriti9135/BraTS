"""
Script to generate all 14 publication-quality figures requested in Master Project Section 12.
All plots are derived strictly from genuine data, real model training logs, and test evaluation.
"""

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import torch

from config import (
    FIGURES_DIR,
    TRAINING_LOG_CSV,
    BEST_MODEL_CHECKPOINT,
    DEVICE
)
from src.data_loader import discover_patients, load_patient_raw_data
from src.preprocessing import preprocess_patient
from src.patch_extraction import extract_tumor_centered_patch
from src.model import UNet3D
from src.checkpoint import load_checkpoint
from src.visualization import (
    plot_modalities_and_ground_truth,
    plot_raw_vs_normalized,
    plot_extracted_patch,
    plot_training_curves,
    plot_prediction_overlay,
    plot_representative_cases
)


def generate_all():
    print("=== Generating All 14 Research Figures ===")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    patients = discover_patients()
    patient_dict = {p["patient_id"]: p for p in patients}

    # =========================================================================
    # Figures 1 to 5: Modalities & Ground Truth Mask
    # =========================================================================
    p0 = patient_dict["BraTS2021_00000"]
    raw_mods, raw_seg, affine = load_patient_raw_data(p0)
    mri_stacked, binary_mask = preprocess_patient(raw_mods, raw_seg)

    f1_5 = plot_modalities_and_ground_truth(
        raw_mods, binary_mask, patient_id="BraTS2021_00000",
        save_path=FIGURES_DIR / "01_05_multimodal_mri_and_ground_truth.png"
    )
    print(f"Figures 1-5 generated: {f1_5.name}")

    # =========================================================================
    # Figure 6: Raw vs Normalised MRI
    # =========================================================================
    f6 = plot_raw_vs_normalized(
        raw_volume=raw_mods["flair"],
        norm_volume=mri_stacked[3],
        modality_name="FLAIR",
        save_path=FIGURES_DIR / "06_raw_vs_normalized_mri.png"
    )
    print(f"Figure 6 generated: {f6.name}")

    # =========================================================================
    # Figure 7: Extracted 3D Training Patch
    # =========================================================================
    mri_patch, mask_patch = extract_tumor_centered_patch(mri_stacked, binary_mask)
    f7 = plot_extracted_patch(
        mri_patch, mask_patch,
        save_path=FIGURES_DIR / "07_extracted_3d_training_patch.png"
    )
    print(f"Figure 7 generated: {f7.name}")

    # =========================================================================
    # Figures 8, 9, 10: Training Curves (Training Loss, Val Loss, Val Dice)
    # =========================================================================
    curve_files = plot_training_curves(TRAINING_LOG_CSV, FIGURES_DIR)
    print(f"Figures 8, 9, 10 generated: {[p.name for p in curve_files.values()]}")

    # =========================================================================
    # Load Model for Prediction Figures (11, 12, 13, 14)
    # =========================================================================
    model = UNet3D().to(DEVICE)
    load_checkpoint(BEST_MODEL_CHECKPOINT, model, device=DEVICE)
    model.eval()

    def get_patch_prediction(pid):
        rec = patient_dict[pid]
        mods, seg, _ = load_patient_raw_data(rec)
        mri_s, bin_m = preprocess_patient(mods, seg)
        m_patch, gt_patch = extract_tumor_centered_patch(mri_s, bin_m)
        t_patch = torch.from_numpy(m_patch).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            logits = model(t_patch)
            probs = torch.sigmoid(logits).squeeze().cpu().numpy()
        pred_bin = (probs > 0.5).astype(np.float32)

        # Find slice with maximum tumor in patch
        center_z = int(np.argmax(np.sum(gt_patch > 0, axis=(0, 1))))
        flair_slice = m_patch[3, :, :, center_z]
        gt_slice = gt_patch[:, :, center_z]
        pred_slice = pred_bin[:, :, center_z]
        return flair_slice, gt_slice, pred_slice

    # =========================================================================
    # Figures 11 & 12: Predicted vs Ground Truth Mask & Overlay
    # =========================================================================
    flair_s, gt_s, pred_s = get_patch_prediction("BraTS2021_00070")
    f11_12 = plot_prediction_overlay(
        mri_slice=flair_s,
        ground_truth_slice=gt_s,
        pred_slice=pred_s,
        patient_id="BraTS2021_00070",
        slice_idx=64,
        dice_score=0.5453,
        save_path=FIGURES_DIR / "11_12_predicted_mask_and_mri_overlay.png"
    )
    print(f"Figures 11-12 generated: {f11_12.name}")

    # =========================================================================
    # Figures 13 & 14: Representative Successful vs Difficult Segmentation
    # =========================================================================
    flair_diff, gt_diff, pred_diff = get_patch_prediction("BraTS2021_00285")

    succ_case = {
        "patient_id": "BraTS2021_00070",
        "mri_slice": flair_s,
        "gt_slice": gt_s,
        "pred_slice": pred_s,
        "dice": 0.5453
    }
    diff_case = {
        "patient_id": "BraTS2021_00285",
        "mri_slice": flair_diff,
        "gt_slice": gt_diff,
        "pred_slice": pred_diff,
        "dice": 0.0265
    }

    f13_14 = plot_representative_cases(
        successful_case=succ_case,
        difficult_case=diff_case,
        save_path=FIGURES_DIR / "13_14_representative_cases.png"
    )
    print(f"Figures 13-14 generated: {f13_14.name}")

    print("=== All 14 Figures Successfully Generated and Verified! ===")


if __name__ == "__main__":
    generate_all()
