"""
Data preprocessing pipeline for BraTS 2021 multimodal MRI scans.
Includes modality-wise non-zero Z-score normalisation, 4-channel volume stacking,
and binary whole-tumor mask conversion.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np

from config import MODALITIES


def zscore_normalize_nonzero(volume: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Apply Z-score normalisation separately to non-zero voxels of an MRI volume.
    Background voxels (value == 0) remain 0.

    Formula:
        normalized = (voxel - mean) / std  for voxel > 0
        normalized = 0                      for voxel == 0

    Args:
        volume: 3D numpy array representing a single MRI modality.
        eps: Small epsilon to prevent division by zero when std is near zero.

    Returns:
        3D numpy array of normalized MRI volume with float32 precision.
    """
    volume = volume.astype(np.float32)
    mask = volume > 0

    if not np.any(mask):
        # Empty volume (all background)
        return np.zeros_like(volume, dtype=np.float32)

    nonzero_voxels = volume[mask]
    mean = nonzero_voxels.mean()
    std = nonzero_voxels.std()

    if std < eps:
        std = 1.0

    normalized = np.zeros_like(volume, dtype=np.float32)
    normalized[mask] = (nonzero_voxels - mean) / std
    return normalized


def stack_modalities(modalities_dict: Dict[str, np.ndarray],
                     modality_order: Optional[List[str]] = None) -> np.ndarray:
    """
    Stack multiple normalized 3D MRI modalities into a single 4D array.

    Args:
        modalities_dict: Dictionary mapping modality names to 3D arrays.
        modality_order: List of modality keys in order. Defaults to ['t1', 't1ce', 't2', 'flair'].

    Returns:
        4D numpy array with shape (num_modalities, H, W, D).
    """
    if modality_order is None:
        modality_order = MODALITIES

    normalized_channels = []
    for mod in modality_order:
        if mod not in modalities_dict:
            raise KeyError(f"Modality '{mod}' missing from input dictionary.")
        norm_vol = zscore_normalize_nonzero(modalities_dict[mod])
        normalized_channels.append(norm_vol)

    # Shape: (4, H, W, D)
    stacked = np.stack(normalized_channels, axis=0).astype(np.float32)
    return stacked


def convert_to_binary_mask(seg_volume: np.ndarray) -> np.ndarray:
    """
    Convert multiclass BraTS segmentation mask to a binary whole-tumor mask.
    Original labels: 0=Background, 1=Necrotic/Non-enhancing tumor core (NCR/NET),
                     2=Peritumoral edema (ED), 4=GD-enhancing tumor (ET).
    Binary mask: 0=Background, 1=Whole Tumor (WT).

    Args:
        seg_volume: 3D numpy array of integer labels.

    Returns:
        3D numpy array of float32 values (0.0 or 1.0).
    """
    binary_mask = (seg_volume > 0).astype(np.float32)
    return binary_mask


def preprocess_patient(modalities_dict: Dict[str, np.ndarray],
                       seg_volume: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Full patient preprocessing pipeline:
    1. Z-score normalizes each modality on non-zero brain voxels.
    2. Stacks modalities into shape (4, H, W, D).
    3. Converts segmentation to binary whole-tumor mask (H, W, D) if provided.

    Args:
        modalities_dict: Dict of raw 3D modality arrays.
        seg_volume: Optional raw 3D segmentation mask.

    Returns:
        Tuple of (stacked_mri, binary_mask).
    """
    stacked_mri = stack_modalities(modalities_dict)

    binary_mask = None
    if seg_volume is not None:
        binary_mask = convert_to_binary_mask(seg_volume)

    return stacked_mri, binary_mask
