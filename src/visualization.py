"""
Publication-ready visualisations for BraTS 2021 Brain Tumor Segmentation.
Implements the 14 required figures specified in the project instruction:
1-5: Modalities & Ground-truth (T1, T1ce, T2, FLAIR, Seg)
6: Normalized vs Raw MRI
7: Extracted 3D training patch
8-10: Training & Validation Loss and Dice curves
11-12: Predicted vs Ground-truth mask and MRI overlay
13-14: Representative successful and difficult segmentation cases
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from config import FIGURES_DIR, TRAINING_LOG_CSV


def get_center_axial_slice(volume: np.ndarray, mask: Optional[np.ndarray] = None) -> int:
    """Find the axial slice index with the largest tumor cross-section or volume center."""
    if mask is not None and np.any(mask > 0):
        # Sum along H and W to find slice along depth (Z) axis with maximum tumor voxels
        tumor_per_slice = np.sum(mask > 0, axis=(0, 1))
        return int(np.argmax(tumor_per_slice))
    return volume.shape[-1] // 2


def plot_modalities_and_ground_truth(
    modalities_dict: Dict[str, np.ndarray],
    seg_mask: np.ndarray,
    patient_id: str = "BraTS2021_Example",
    slice_idx: Optional[int] = None,
    save_path: Optional[Path] = None
) -> Path:
    """
    Generate side-by-side figures for T1, T1ce, T2, FLAIR, and Ground-Truth Segmentation.
    (Figures 1, 2, 3, 4, 5)
    """
    if slice_idx is None:
        slice_idx = get_center_axial_slice(modalities_dict["flair"], seg_mask)

    save_path = Path(save_path) if save_path else FIGURES_DIR / f"{patient_id}_modalities_and_mask.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 5, figsize=(20, 4.5), constrained_layout=True)
    fig.suptitle(f"Patient {patient_id} — Axial Slice {slice_idx} Across Modalities", fontsize=16, fontweight="bold")

    titles = ["1. T1-weighted", "2. T1ce (Contrast)", "3. T2-weighted", "4. FLAIR", "5. Ground Truth Mask"]
    keys = ["t1", "t1ce", "t2", "flair"]

    for i, key in enumerate(keys):
        im = axes[i].imshow(modalities_dict[key][:, :, slice_idx], cmap="gray", origin="lower")
        axes[i].set_title(titles[i], fontsize=13, fontweight="bold")
        axes[i].axis("off")
        plt.colorbar(im, ax=axes[i], fraction=0.046, pad=0.04)

    # Segmentation mask
    mask_slice = seg_mask[:, :, slice_idx]
    im_seg = axes[4].imshow(mask_slice, cmap="viridis", origin="lower")
    axes[4].set_title(titles[4], fontsize=13, fontweight="bold")
    axes[4].axis("off")
    plt.colorbar(im_seg, ax=axes[4], fraction=0.046, pad=0.04)

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    return save_path


def plot_raw_vs_normalized(
    raw_volume: np.ndarray,
    norm_volume: np.ndarray,
    modality_name: str = "FLAIR",
    slice_idx: Optional[int] = None,
    save_path: Optional[Path] = None
) -> Path:
    """
    Compare raw MRI intensity vs Z-score normalized intensities with histograms.
    (Figure 6)
    """
    if slice_idx is None:
        slice_idx = raw_volume.shape[-1] // 2

    save_path = Path(save_path) if save_path else FIGURES_DIR / f"normalization_comparison_{modality_name}.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    fig.suptitle(f"Z-Score Normalisation on Non-Zero Voxels ({modality_name})", fontsize=15, fontweight="bold")

    # Raw image & histogram
    im0 = axes[0, 0].imshow(raw_volume[:, :, slice_idx], cmap="gray", origin="lower")
    axes[0, 0].set_title(f"Raw {modality_name} (Slice {slice_idx})", fontsize=12)
    axes[0, 0].axis("off")
    plt.colorbar(im0, ax=axes[0, 0], fraction=0.046)

    raw_nonzero = raw_volume[raw_volume > 0]
    axes[0, 1].hist(raw_nonzero.ravel(), bins=50, color="steelblue", edgecolor="black", alpha=0.7)
    axes[0, 1].set_title("Raw Intensity Distribution (Brain Voxels)", fontsize=12)
    axes[0, 1].set_xlabel("Voxel Intensity")
    axes[0, 1].set_ylabel("Frequency")

    # Normalized image & histogram
    im1 = axes[1, 0].imshow(norm_volume[:, :, slice_idx], cmap="gray", origin="lower")
    axes[1, 0].set_title(f"Z-Score Normalized {modality_name} (Slice {slice_idx})", fontsize=12)
    axes[1, 0].axis("off")
    plt.colorbar(im1, ax=axes[1, 0], fraction=0.046)

    norm_nonzero = norm_volume[norm_volume != 0]
    axes[1, 1].hist(norm_nonzero.ravel(), bins=50, color="forestgreen", edgecolor="black", alpha=0.7)
    axes[1, 1].set_title(f"Normalized Distribution (Mean={norm_nonzero.mean():.2f}, Std={norm_nonzero.std():.2f})", fontsize=12)
    axes[1, 1].set_xlabel("Standardized Value (Z-Score)")
    axes[1, 1].set_ylabel("Frequency")

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    return save_path


def plot_extracted_patch(
    mri_patch: np.ndarray,
    mask_patch: np.ndarray,
    slice_idx: Optional[int] = None,
    save_path: Optional[Path] = None
) -> Path:
    """
    Visualize 3D extracted training patch (4 channels + mask).
    (Figure 7)
    """
    if slice_idx is None:
        mask_3d = mask_patch.squeeze()
        slice_idx = get_center_axial_slice(mri_patch[0], mask_3d)

    save_path = Path(save_path) if save_path else FIGURES_DIR / "extracted_3d_training_patch.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 5, figsize=(20, 4.2), constrained_layout=True)
    fig.suptitle(f"Extracted 3D Patch (128x128x128) — Center Slice {slice_idx}", fontsize=15, fontweight="bold")

    mod_names = ["T1 Patch", "T1ce Patch", "T2 Patch", "FLAIR Patch"]
    for i in range(4):
        im = axes[i].imshow(mri_patch[i, :, :, slice_idx], cmap="gray", origin="lower")
        axes[i].set_title(mod_names[i], fontsize=12)
        axes[i].axis("off")
        plt.colorbar(im, ax=axes[i], fraction=0.046)

    mask_2d = mask_patch.squeeze()[:, :, slice_idx]
    im_m = axes[4].imshow(mask_2d, cmap="magma", origin="lower")
    axes[4].set_title("Binary Tumor Patch", fontsize=12)
    axes[4].axis("off")
    plt.colorbar(im_m, ax=axes[4], fraction=0.046)

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    return save_path


def plot_training_curves(
    csv_path: Optional[Path] = None,
    save_dir: Optional[Path] = None
) -> Dict[str, Path]:
    """
    Generate actual training history curves from training_results.csv:
    - Figure 8: Training loss vs epoch
    - Figure 9: Validation loss vs epoch
    - Figure 10: Validation Dice vs epoch
    - Combined learning curves summary
    """
    csv_path = Path(csv_path) if csv_path else TRAINING_LOG_CSV
    save_dir = Path(save_dir) if save_dir else FIGURES_DIR

    if not csv_path.exists():
        raise FileNotFoundError(f"[Plot Error] History CSV not found at {csv_path}. Train the model first.")

    df = pd.read_csv(csv_path)
    if len(df) == 0:
        raise ValueError("[Plot Error] Training history CSV is empty.")

    epochs = df["epoch"].values
    saved_plots = {}

    # Figure 8: Training Loss vs Epoch
    p8 = save_dir / "08_training_loss_vs_epoch.png"
    plt.figure(figsize=(7, 5))
    plt.plot(epochs, df["train_loss"], marker="o", color="crimson", linewidth=2, label="Train Loss")
    plt.title("Figure 8: Training Loss vs Epoch", fontsize=14, fontweight="bold")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Total Loss (Dice + BCE)", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(fontsize=11)
    plt.savefig(p8, dpi=300, bbox_inches="tight")
    plt.close()
    saved_plots["fig8"] = p8

    # Figure 9: Validation Loss vs Epoch
    p9 = save_dir / "09_validation_loss_vs_epoch.png"
    plt.figure(figsize=(7, 5))
    plt.plot(epochs, df["val_loss"], marker="s", color="darkorange", linewidth=2, label="Validation Loss")
    plt.title("Figure 9: Validation Loss vs Epoch", fontsize=14, fontweight="bold")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Validation Loss", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(fontsize=11)
    plt.savefig(p9, dpi=300, bbox_inches="tight")
    plt.close()
    saved_plots["fig9"] = p9

    # Figure 10: Validation Dice vs Epoch
    p10 = save_dir / "10_validation_dice_vs_epoch.png"
    plt.figure(figsize=(7, 5))
    plt.plot(epochs, df["val_dice"], marker="^", color="forestgreen", linewidth=2, label="Validation Dice")
    plt.title("Figure 10: Validation Dice Coefficient vs Epoch", fontsize=14, fontweight="bold")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Dice Similarity Coefficient (DSC)", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(fontsize=11)
    plt.savefig(p10, dpi=300, bbox_inches="tight")
    plt.close()
    saved_plots["fig10"] = p10

    # Combined Learning Curve Figure
    p_comb = save_dir / "training_summary_curves.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)

    ax1.plot(epochs, df["train_loss"], "r-o", label="Train Loss")
    ax1.plot(epochs, df["val_loss"], "b-s", label="Val Loss")
    ax1.set_title("Loss Convergence", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend()

    ax2.plot(epochs, df["val_dice"], "g-^", label="Val Dice Score")
    ax2.set_title("Validation Dice Evolution", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Dice Coefficient")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend()

    plt.savefig(p_comb, dpi=300, bbox_inches="tight")
    plt.close()
    saved_plots["combined"] = p_comb

    return saved_plots


def plot_prediction_overlay(
    mri_slice: np.ndarray,
    ground_truth_slice: np.ndarray,
    pred_slice: np.ndarray,
    patient_id: str = "Test_Patient",
    slice_idx: int = 0,
    dice_score: Optional[float] = None,
    save_path: Optional[Path] = None
) -> Path:
    """
    Plot predicted mask, ground-truth mask, and MRI overlays.
    (Figures 11, 12)
    """
    save_path = Path(save_path) if save_path else FIGURES_DIR / f"{patient_id}_prediction_comparison.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5), constrained_layout=True)
    dice_str = f" (Dice: {dice_score:.4f})" if dice_score is not None else ""
    fig.suptitle(f"Segmentation Results — Patient {patient_id} (Axial Slice {slice_idx}){dice_str}",
                 fontsize=14, fontweight="bold")

    # 1. MRI background
    axes[0].imshow(mri_slice, cmap="gray", origin="lower")
    axes[0].set_title("1. FLAIR MRI", fontsize=12)
    axes[0].axis("off")

    # 2. Ground truth
    axes[1].imshow(ground_truth_slice, cmap="viridis", origin="lower")
    axes[1].set_title("2. Ground Truth Mask", fontsize=12)
    axes[1].axis("off")

    # 3. Predicted mask
    axes[2].imshow(pred_slice, cmap="plasma", origin="lower")
    axes[2].set_title("3. 3D U-Net Prediction", fontsize=12)
    axes[2].axis("off")

    # 4. Color overlay (Green=Ground Truth, Red=Prediction, Yellow=Agreement/Overlap)
    axes[3].imshow(mri_slice, cmap="gray", origin="lower")
    overlay = np.zeros((*mri_slice.shape, 4), dtype=np.float32)
    # Target in Green: channel 1
    overlay[ground_truth_slice > 0.5, 1] = 1.0
    overlay[ground_truth_slice > 0.5, 3] = 0.4
    # Prediction in Red: channel 0
    overlay[pred_slice > 0.5, 0] = 1.0
    overlay[pred_slice > 0.5, 3] = 0.5
    # Overlap shows as Yellow (Red + Green)
    axes[3].imshow(overlay, origin="lower")
    axes[3].set_title("4. Overlay (Yellow=Overlap)", fontsize=12)
    axes[3].axis("off")

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    return save_path


def plot_representative_cases(
    successful_case: Dict[str, Any],
    difficult_case: Dict[str, Any],
    save_path: Optional[Path] = None
) -> Path:
    """
    Generate side-by-side comparison of representative successful vs difficult segmentation.
    (Figures 13, 14)
    """
    save_path = Path(save_path) if save_path else FIGURES_DIR / "13_14_representative_cases.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 4, figsize=(18, 9), constrained_layout=True)
    fig.suptitle("Figures 13 & 14: Representative Successful vs Difficult Segmentation Cases",
                 fontsize=15, fontweight="bold")

    cases = [
        ("Figure 13: Successful Segmentation (High Dice)", successful_case, 0),
        ("Figure 14: Difficult / Low Contrast Case", difficult_case, 1)
    ]

    for title, case, row in cases:
        mri = case["mri_slice"]
        gt = case["gt_slice"]
        pred = case["pred_slice"]
        dice = case.get("dice", 0.0)
        pid = case.get("patient_id", "Case")

        axes[row, 0].imshow(mri, cmap="gray", origin="lower")
        axes[row, 0].set_title(f"{title}\n{pid} FLAIR", fontsize=11, fontweight="bold")
        axes[row, 0].axis("off")

        axes[row, 1].imshow(gt, cmap="viridis", origin="lower")
        axes[row, 1].set_title(f"Ground Truth", fontsize=11)
        axes[row, 1].axis("off")

        axes[row, 2].imshow(pred, cmap="plasma", origin="lower")
        axes[row, 2].set_title(f"3D U-Net Output (DSC: {dice:.4f})", fontsize=11)
        axes[row, 2].axis("off")

        axes[row, 3].imshow(mri, cmap="gray", origin="lower")
        overlay = np.zeros((*mri.shape, 4), dtype=np.float32)
        overlay[gt > 0.5, 1] = 1.0
        overlay[gt > 0.5, 3] = 0.4
        overlay[pred > 0.5, 0] = 1.0
        overlay[pred > 0.5, 3] = 0.5
        axes[row, 3].imshow(overlay, origin="lower")
        axes[row, 3].set_title("Overlay (Yellow=Agreement)", fontsize=11)
        axes[row, 3].axis("off")

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    return save_path
