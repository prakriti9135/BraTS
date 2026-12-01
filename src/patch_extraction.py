"""
3D Patch Extraction and Sliding-Window Inference module for BraTS 2021.
Supports tumor-centred patch sampling for training, random brain patch sampling,
and sliding-window whole-volume inference without ground-truth masks.
"""

from typing import Tuple, Optional, Generator
import numpy as np
import torch
from config import PATCH_SIZE


def compute_crop_indices(center_coord: int, volume_dim: int, patch_dim: int) -> Tuple[int, int, int, int]:
    """
    Calculate 1D start/end slice indices with safe boundary clipping and padding offsets.

    Args:
        center_coord: Desired center point along this axis.
        volume_dim: Total size of the volume along this axis.
        patch_dim: Desired patch size along this axis.

    Returns:
        Tuple of (slice_start, slice_end, pad_before, pad_after).
    """
    if volume_dim < patch_dim:
        # Volume is smaller than patch size; take entire dimension and pad
        slice_start = 0
        slice_end = volume_dim
        total_pad = patch_dim - volume_dim
        pad_before = total_pad // 2
        pad_after = total_pad - pad_before
        return slice_start, slice_end, pad_before, pad_after

    # Compute starting index centered on coordinate
    half_patch = patch_dim // 2
    start = center_coord - half_patch

    # Safe boundary clipping
    if start < 0:
        start = 0
    elif start + patch_dim > volume_dim:
        start = volume_dim - patch_dim

    end = start + patch_dim
    return start, end, 0, 0


def extract_tumor_centered_patch(
    mri_volume: np.ndarray,
    mask_volume: np.ndarray,
    patch_size: Tuple[int, int, int] = PATCH_SIZE,
    jitter: int = 0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract a 3D sub-volume centered on the tumor centroid from multimodal MRI and mask.
    Handles volume boundaries with safe coordinate clipping.

    Args:
        mri_volume: 4D numpy array with shape (4, H, W, D).
        mask_volume: 3D numpy array with shape (H, W, D).
        patch_size: Tuple (pH, pW, pD), default (128, 128, 128).
        jitter: Maximum random pixel offset to add to the centroid for augmentation.

    Returns:
        Tuple of:
            - mri_patch: 4D numpy array with shape (4, pH, pW, pD).
            - mask_patch: 3D numpy array with shape (pH, pW, pD).
    """
    _, H, W, D = mri_volume.shape
    pH, pW, pD = patch_size

    # Locate tumor coordinates
    tumor_coords = np.argwhere(mask_volume > 0)

    if len(tumor_coords) > 0:
        # Centroid of tumor
        centroid = np.mean(tumor_coords, axis=0).astype(int)
    else:
        # Fallback: centroid of non-zero brain tissue across modalities
        brain_coords = np.argwhere(np.abs(mri_volume[0]) > 1e-4)
        if len(brain_coords) > 0:
            centroid = np.mean(brain_coords, axis=0).astype(int)
        else:
            centroid = np.array([H // 2, W // 2, D // 2], dtype=int)

    # Apply random jitter if specified
    if jitter > 0:
        offset = np.random.randint(-jitter, jitter + 1, size=3)
        centroid = centroid + offset

    # Compute crop and pad indices for all 3 spatial dimensions
    y_start, y_end, y_pad_b, y_pad_a = compute_crop_indices(centroid[0], H, pH)
    x_start, x_end, x_pad_b, x_pad_a = compute_crop_indices(centroid[1], W, pW)
    z_start, z_end, z_pad_b, z_pad_a = compute_crop_indices(centroid[2], D, pD)

    # Crop
    mri_crop = mri_volume[:, y_start:y_end, x_start:x_end, z_start:z_end]
    mask_crop = mask_volume[y_start:y_end, x_start:x_end, z_start:z_end]

    # Pad if any dimension is smaller than patch_size
    if any([y_pad_b, y_pad_a, x_pad_b, x_pad_a, z_pad_b, z_pad_a]):
        mri_crop = np.pad(
            mri_crop,
            ((0, 0), (y_pad_b, y_pad_a), (x_pad_b, x_pad_a), (z_pad_b, z_pad_a)),
            mode="constant",
            constant_values=0.0
        )
        mask_crop = np.pad(
            mask_crop,
            ((y_pad_b, y_pad_a), (x_pad_b, x_pad_a), (z_pad_b, z_pad_a)),
            mode="constant",
            constant_values=0.0
        )

    return mri_crop.astype(np.float32), mask_crop.astype(np.float32)


def sliding_window_predict(
    model: torch.nn.Module,
    mri_volume: np.ndarray,
    patch_size: Tuple[int, int, int] = PATCH_SIZE,
    stride: Optional[Tuple[int, int, int]] = None,
    device: Optional[torch.device] = None,
    batch_size: int = 1
) -> np.ndarray:
    """
    Perform whole-volume inference using sliding-window prediction without ground-truth masks.
    Overlapping predictions are aggregated via Gaussian-like or uniform averaging.

    Args:
        model: Trained UNet3D PyTorch model.
        mri_volume: 4D numpy array with shape (4, H, W, D).
        patch_size: (pH, pW, pD), default (128, 128, 128).
        stride: Step size between windows, default is half patch size (64, 64, 64).
        device: Torch device (CPU or CUDA).
        batch_size: Number of patches to predict simultaneously.

    Returns:
        3D numpy array of probabilities with shape (H, W, D).
    """
    if device is None:
        device = next(model.parameters()).device

    if stride is None:
        stride = (patch_size[0] // 2, patch_size[1] // 2, patch_size[2] // 2)

    _, H, W, D = mri_volume.shape
    pH, pW, pD = patch_size
    sH, sW, sD = stride

    # Output accumulation buffers
    pred_accumulator = np.zeros((H, W, D), dtype=np.float32)
    count_accumulator = np.zeros((H, W, D), dtype=np.float32)

    # Generate grid coordinates
    def get_steps(dim_size, patch_dim, step_size):
        steps = list(range(0, dim_size - patch_dim + 1, step_size))
        if steps[-1] + patch_dim < dim_size:
            steps.append(dim_size - patch_dim)
        return steps

    y_steps = get_steps(H, pH, sH)
    x_steps = get_steps(W, pW, sW)
    z_steps = get_steps(D, pD, sD)

    model.eval()
    with torch.no_grad():
        for y in y_steps:
            for x in x_steps:
                for z in z_steps:
                    patch = mri_volume[:, y:y+pH, x:x+pW, z:z+pD]
                    patch_tensor = torch.from_numpy(patch).unsqueeze(0).to(device)  # (1, 4, pH, pW, pD)

                    logits = model(patch_tensor)
                    probs = torch.sigmoid(logits).squeeze(0).squeeze(0).cpu().numpy()  # (pH, pW, pD)

                    pred_accumulator[y:y+pH, x:x+pW, z:z+pD] += probs
                    count_accumulator[y:y+pH, x:x+pW, z:z+pD] += 1.0

    # Avoid division by zero
    nonzero_counts = count_accumulator > 0
    full_prediction = np.zeros_like(pred_accumulator)
    full_prediction[nonzero_counts] = pred_accumulator[nonzero_counts] / count_accumulator[nonzero_counts]

    return full_prediction
