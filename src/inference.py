"""
Inference pipeline for BraTS 2021 Brain Tumor Segmentation.
Predicts whole-tumor binary segmentation on raw, unseen multimodal MRI scans
using sliding-window volumetric inference and exports clinical NIfTI (.nii.gz) files.
"""

from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import nibabel as nib
import torch

from config import (
    DEVICE,
    BEST_MODEL_CHECKPOINT,
    PREDICTIONS_DIR,
    SIGMOID_THRESHOLD
)
from src.model import UNet3D
from src.checkpoint import load_checkpoint
from src.data_loader import load_patient_raw_data, load_nifti_file
from src.preprocessing import preprocess_patient
from src.patch_extraction import sliding_window_predict
from src.visualization import plot_prediction_overlay
from src.utils import setup_logger

logger = setup_logger("Inference")


def predict_patient_full_volume(
    patient_record: Dict[str, str],
    model: Optional[torch.nn.Module] = None,
    checkpoint_path: Optional[Path] = None,
    device: Optional[torch.device] = None,
    output_dir: Optional[Path] = None,
    threshold: float = SIGMOID_THRESHOLD,
    save_nifti: bool = True
) -> Dict[str, Any]:
    """
    Perform complete volumetric inference for a patient:
    1. Loads 4 modalities (and ground truth if available).
    2. Applies Z-score normalization and stacks channels.
    3. Uses sliding-window prediction across the full 3D volume.
    4. Thresholds probabilities into a binary mask.
    5. Saves prediction as a NIfTI .nii.gz file matching original spatial affine.

    Returns:
        Dictionary with probability map, binary mask, and saved file paths.
    """
    device = device if device else DEVICE
    output_dir = Path(output_dir) if output_dir else PREDICTIONS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    patient_id = patient_record.get("patient_id", "Patient")

    # 1. Load model if not provided
    if model is None:
        checkpoint_path = Path(checkpoint_path) if checkpoint_path else BEST_MODEL_CHECKPOINT
        model = UNet3D().to(device)
        load_checkpoint(checkpoint_path, model, device=device)

    model.eval()

    # 2. Load raw modalities and affine
    modalities_dict, seg_volume, affine = load_patient_raw_data(patient_record)

    # 3. Preprocess modalities
    stacked_mri, binary_ground_truth = preprocess_patient(modalities_dict, seg_volume)

    # 4. Perform sliding-window prediction on the full 3D volume
    logger.info(f"Running full-volume sliding window inference on {patient_id} ({stacked_mri.shape})...")
    probs = sliding_window_predict(
        model=model,
        mri_volume=stacked_mri,
        patch_size=(128, 128, 128),
        stride=(64, 64, 64),
        device=device
    )

    pred_binary = (probs > threshold).astype(np.uint8)
    tumor_voxel_count = int(np.sum(pred_binary))
    logger.info(f"Inference complete: {tumor_voxel_count} tumor voxels identified.")

    # 5. Save NIfTI mask
    nifti_path = None
    if save_nifti:
        nifti_path = output_dir / f"{patient_id}_predicted_tumor_mask.nii.gz"
        pred_nii = nib.Nifti1Image(pred_binary, affine=affine)
        nib.save(pred_nii, str(nifti_path))
        logger.info(f"Saved predicted segmentation NIfTI to: {nifti_path}")

    # 6. Generate overlay visualization
    center_z = int(np.argmax(np.sum(pred_binary, axis=(0, 1)))) if tumor_voxel_count > 0 else 75
    flair_slice = modalities_dict["flair"][:, :, center_z]
    pred_slice = pred_binary[:, :, center_z]
    gt_slice = binary_ground_truth[:, :, center_z] if binary_ground_truth is not None else np.zeros_like(pred_slice)

    fig_path = output_dir / f"{patient_id}_prediction_visualization.png"
    plot_prediction_overlay(
        mri_slice=flair_slice,
        ground_truth_slice=gt_slice,
        pred_slice=pred_slice,
        patient_id=patient_id,
        slice_idx=center_z,
        save_path=fig_path
    )

    return {
        "patient_id": patient_id,
        "probability_volume": probs,
        "binary_mask": pred_binary,
        "tumor_voxel_count": tumor_voxel_count,
        "nifti_path": str(nifti_path) if nifti_path else None,
        "figure_path": str(fig_path)
    }
