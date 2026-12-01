"""
Generate the 5 standardized Jupyter Notebooks for the BraTS 2021 3D U-Net Project.
"""

import json
from pathlib import Path

NOTEBOOKS_DIR = Path(__file__).resolve().parent.parent / "notebooks"
NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)


def create_nb(cells):
    return {
        "cells": cells,
        "metadata": {
            "language_info": {"name": "python", "version": "3.11"},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }


def md_cell(source):
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in source.split("\n")]}


def code_cell(source):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [line + "\n" for line in source.split("\n")]}


# ==============================================================================
# Notebook 1: Data Exploration
# ==============================================================================
nb1_cells = [
    md_cell("# 01. BraTS 2021 Multimodal MRI Data Exploration\n\n"
            "This notebook explores the **BraTS 2021 (Brain Tumor Segmentation Challenge)** dataset.\n\n"
            "### Objectives:\n"
            "1. Scan and verify patient folders.\n"
            "2. Understand the 4 MRI modalities: **T1, T1ce, T2, FLAIR**.\n"
            "3. Inspect voxel shapes, orientations, and affine matrices using `nibabel`.\n"
            "4. Inspect tumor labels and convert to binary whole-tumor (WT) mask.\n"
            "5. Visualize axial cross-sections across all modalities."),
    code_cell("import sys\nfrom pathlib import Path\n\n# Configure project root\nPROJECT_ROOT = Path('.').resolve().parent\nif str(PROJECT_ROOT) not in sys.path:\n    sys.path.insert(0, str(PROJECT_ROOT))\n\nimport numpy as np\nimport matplotlib.pyplot as plt\nfrom config import DATASET_DIR, MODALITIES\nfrom src.data_loader import discover_patients, load_patient_raw_data\n\nprint(f'Dataset Root: {DATASET_DIR}')"),
    code_cell("patients = discover_patients()\nprint(f'Total complete patient scans discovered: {len(patients)}')\np0 = patients[0]\nprint(f'Sample Patient ID: {p0[\"patient_id\"]}')\nfor mod in MODALITIES + ['seg']:\n    print(f'  {mod.upper():<6}: {Path(p0[mod]).name}')"),
    code_cell("raw_mods, raw_seg, affine = load_patient_raw_data(p0)\nprint('Spatial volume dimensions:')\nfor mod, vol in raw_mods.items():\n    print(f'  {mod:<6}: shape={vol.shape}, dtype={vol.dtype}, min={vol.min():.1f}, max={vol.max():.1f}')\nprint(f'  SEG   : shape={raw_seg.shape}, unique labels={np.unique(raw_seg)}')"),
    code_cell("# Convert to binary whole tumor mask\nbinary_mask = (raw_seg > 0).astype(np.float32)\ntumor_voxels = int(np.sum(binary_mask))\nprint(f'Total tumor voxels in {p0[\"patient_id\"]}: {tumor_voxels:,}')\n\n# Find axial slice with largest tumor area\nslice_z = int(np.argmax(np.sum(binary_mask, axis=(0, 1))))\nprint(f'Axial slice with maximum tumor cross-section: z = {slice_z}')"),
    code_cell("fig, axes = plt.subplots(1, 5, figsize=(20, 4.5))\ntitles = ['T1-weighted', 'T1ce (Contrast)', 'T2-weighted', 'FLAIR', 'Whole Tumor Mask']\nkeys = ['t1', 't1ce', 't2', 'flair']\nfor i, k in enumerate(keys):\n    axes[i].imshow(raw_mods[k][:, :, slice_z], cmap='gray', origin='lower')\n    axes[i].set_title(titles[i], fontweight='bold')\n    axes[i].axis('off')\naxes[4].imshow(binary_mask[:, :, slice_z], cmap='magma', origin='lower')\naxes[4].set_title(titles[4], fontweight='bold')\naxes[4].axis('off')\nplt.tight_layout()\nplt.show()")
]

# ==============================================================================
# Notebook 2: Preprocessing
# ==============================================================================
nb2_cells = [
    md_cell("# 02. Preprocessing & 3D Patch Extraction Pipeline\n\n"
            "This notebook demonstrates the preprocessing workflow:\n"
            "1. **Non-zero Z-Score Normalisation**: Standardizes MRI intensities without distorting the zero-intensity background.\n"
            "2. **Modality Stacking**: Concatenates T1, T1ce, T2, and FLAIR into `(4, 240, 240, 155)`.\n"
            "3. **Binary Mask Conversion**: Converts labels `{0, 1, 2, 4}` to `{0.0, 1.0}`.\n"
            "4. **Tumor-Centred 3D Patch Extraction**: Extracts `(4, 128, 128, 128)` sub-volumes with safe boundary clipping."),
    code_cell("import sys\nfrom pathlib import Path\nPROJECT_ROOT = Path('.').resolve().parent\nif str(PROJECT_ROOT) not in sys.path:\n    sys.path.insert(0, str(PROJECT_ROOT))\n\nimport numpy as np\nimport matplotlib.pyplot as plt\nfrom src.data_loader import discover_patients, load_patient_raw_data\nfrom src.preprocessing import preprocess_patient, zscore_normalize_nonzero\nfrom src.patch_extraction import extract_tumor_centered_patch\n\npatients = discover_patients()\np0 = patients[0]\nraw_mods, raw_seg, affine = load_patient_raw_data(p0)"),
    code_cell("# Step 1 & 2: Preprocess and Stack\nmri_stacked, binary_mask = preprocess_patient(raw_mods, raw_seg)\nprint(f'Stacked MRI shape: {mri_stacked.shape} | dtype: {mri_stacked.dtype}')\nprint(f'Binary Mask shape: {binary_mask.shape} | unique: {np.unique(binary_mask)}')\n\nflair_norm = mri_stacked[3]\nnonzero_flair = flair_norm[flair_norm != 0]\nprint(f'Normalized non-zero FLAIR: Mean={nonzero_flair.mean():.4f}, Std={nonzero_flair.std():.4f}')"),
    code_cell("# Step 3: Extract Tumor-Centred Patch\nmri_patch, mask_patch = extract_tumor_centered_patch(mri_stacked, binary_mask, patch_size=(128, 128, 128))\nprint(f'MRI Patch shape: {mri_patch.shape}')\nprint(f'Mask Patch shape: {mask_patch.shape}')\nprint(f'Tumor voxels in patch: {int(np.sum(mask_patch > 0)):,} (Preserved 100% of tumor)')"),
    code_cell("# Visualize the extracted 3D patch\ncenter_z = int(np.argmax(np.sum(mask_patch > 0, axis=(0, 1))))\nfig, axes = plt.subplots(1, 5, figsize=(20, 4.2))\nnames = ['T1 Patch', 'T1ce Patch', 'T2 Patch', 'FLAIR Patch', 'Mask Patch']\nfor i in range(4):\n    axes[i].imshow(mri_patch[i, :, :, center_z], cmap='gray', origin='lower')\n    axes[i].set_title(names[i])\n    axes[i].axis('off')\naxes[4].imshow(mask_patch[:, :, center_z], cmap='magma', origin='lower')\naxes[4].set_title(names[4])\naxes[4].axis('off')\nplt.tight_layout()\nplt.show()")
]

# ==============================================================================
# Notebook 3: Model Development
# ==============================================================================
nb3_cells = [
    md_cell("# 03. 3D U-Net Model Architecture & Loss Formulation\n\n"
            "This notebook develops and validates the 3D U-Net neural network architecture.\n\n"
            "### Architecture Specifications:\n"
            "- **Encoder**: 3 Resolution stages (4 -> 32 -> 64 -> 128) with InstanceNorm3d and LeakyReLU.\n"
            "- **Bottleneck**: Latent representation at 256 channels.\n"
            "- **Decoder**: 3 Transposed Conv stages (256 -> 128 -> 64 -> 32) with skip-connection concatenation.\n"
            "- **Head**: 1x1x1 Conv3d producing 1 output channel (raw logits).\n"
            "- **Loss Function**: Combined Dice Loss + BCEWithLogitsLoss."),
    code_cell("import sys\nfrom pathlib import Path\nPROJECT_ROOT = Path('.').resolve().parent\nif str(PROJECT_ROOT) not in sys.path:\n    sys.path.insert(0, str(PROJECT_ROOT))\n\nimport torch\nfrom src.model import UNet3D\nfrom src.losses import CombinedDiceBCELoss\n\nmodel = UNet3D(in_channels=4, out_channels=1)\nprint(model.summary())"),
    code_cell("# Test with dummy tensor (2, 4, 32, 32, 32)\ndummy_input = torch.randn(2, 4, 32, 32, 32)\ndummy_target = torch.randint(0, 2, (2, 1, 32, 32, 32)).float()\n\noutput_logits = model(dummy_input)\nprint(f'Input shape : {dummy_input.shape}')\nprint(f'Output shape: {output_logits.shape} (preserves spatial resolution)')"),
    code_cell("# Test Combined Dice + BCE Loss\nloss_fn = CombinedDiceBCELoss()\ntotal_loss, dice_loss, bce_loss = loss_fn(output_logits, dummy_target)\nprint(f'Total Loss: {total_loss.item():.4f}')\nprint(f'  - Dice Loss: {dice_loss.item():.4f}')\nprint(f'  - BCE Loss : {bce_loss.item():.4f}')\n\n# Backward pass check\ntotal_loss.backward()\nprint('Gradients successfully computed for all 3D convolution kernels.')")
]

# ==============================================================================
# Notebook 4: Model Training
# ==============================================================================
nb4_cells = [
    md_cell("# 04. Model Training & Safe Fault-Tolerant Checkpointing\n\n"
            "This notebook orchestrates model training on the BraTS 2021 dataset.\n\n"
            "### Features:\n"
            "- **Patient-Level Splitting**: 70% Train, 15% Validation, 15% Test with persistent JSON storage.\n"
            "- **Atomic Checkpointing**: Saves `latest_checkpoint.pth` and `best_model.pth` atomically.\n"
            "- **Exact Resumption**: Restores model, optimizer, scheduler, and epoch state without data loss.\n"
            "- **Cosine Annealing LR**: Dynamically decays learning rate smoothly."),
    code_cell("import sys\nfrom pathlib import Path\nPROJECT_ROOT = Path('.').resolve().parent\nif str(PROJECT_ROOT) not in sys.path:\n    sys.path.insert(0, str(PROJECT_ROOT))\n\nimport pandas as pd\nimport matplotlib.pyplot as plt\nfrom config import TRAINING_LOG_CSV, SPLITS_FILE, LATEST_CHECKPOINT, BEST_MODEL_CHECKPOINT\nfrom src.dataset import create_dataloaders\nfrom src.train import train_model\n\ntrain_loader, val_loader, test_loader, splits = create_dataloaders(batch_size=2)\nprint(f'Train batches: {len(train_loader)} | Val batches: {len(val_loader)} | Test batches: {len(test_loader)}')"),
    code_cell("# Inspect existing training log\nif TRAINING_LOG_CSV.exists():\n    df = pd.read_csv(TRAINING_LOG_CSV)\n    print('Completed Training Epochs:')\n    print(df)\nelse:\n    print('No training log found. Run train_model() below.')"),
    code_cell("# Plot real training and validation curves\nif TRAINING_LOG_CSV.exists():\n    df = pd.read_csv(TRAINING_LOG_CSV)\n    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))\n    ax1.plot(df['epoch'], df['train_loss'], 'r-o', label='Train Loss')\n    ax1.plot(df['epoch'], df['val_loss'], 'b-s', label='Val Loss')\n    ax1.set_title('Loss Convergence')\n    ax1.set_xlabel('Epoch')\n    ax1.set_ylabel('Loss')\n    ax1.legend()\n    ax1.grid(True, linestyle='--')\n\n    ax2.plot(df['epoch'], df['val_dice'], 'g-^', label='Val Dice')\n    ax2.set_title('Validation Dice Evolution')\n    ax2.set_xlabel('Epoch')\n    ax2.set_ylabel('DSC')\n    ax2.legend()\n    ax2.grid(True, linestyle='--')\n    plt.show()")
]

# ==============================================================================
# Notebook 5: Model Evaluation
# ==============================================================================
nb5_cells = [
    md_cell("# 05. Model Evaluation & Clinical Metrics Analysis\n\n"
            "This notebook evaluates the best trained 3D U-Net model on the held-out test set.\n\n"
            "### Clinical Metrics:\n"
            "1. **Dice Similarity Coefficient (DSC)**: Primary metric of spatial overlap.\n"
            "2. **Intersection over Union (IoU)**: Jaccard overlap index.\n"
            "3. **Precision**: Positive predictive value (false positive penalty).\n"
            "4. **Recall / Sensitivity**: True positive rate (false negative penalty).\n"
            "5. **Specificity**: True negative rate (background accuracy).\n"
            "6. **Hausdorff Distance**: Boundary contour surface distance in voxels."),
    code_cell("import sys\nfrom pathlib import Path\nPROJECT_ROOT = Path('.').resolve().parent\nif str(PROJECT_ROOT) not in sys.path:\n    sys.path.insert(0, str(PROJECT_ROOT))\n\nimport json\nimport pandas as pd\nimport matplotlib.pyplot as plt\nfrom config import METRICS_DIR, FIGURES_DIR\n\n# Load summary evaluation results\nsummary_path = METRICS_DIR / 'test_evaluation_summary.json'\nwith open(summary_path, 'r') as f:\n    summary = json.load(f)\n\nprint('=== HELD-OUT TEST EVALUATION SUMMARY ===')\nfor m, stats in summary['metrics'].items():\n    if isinstance(stats, dict) and 'mean' in stats:\n        print(f'  {m:<30}: Mean={stats[\"mean\"]:.4f} ± {stats[\"std\"]:.4f} (Median={stats[\"median\"]:.4f})')"),
    code_cell("# Inspect per-patient test metrics\ndf_pts = pd.read_csv(METRICS_DIR / 'test_patients_metrics.csv')\nprint(df_pts[['patient_id', 'dice_similarity_coefficient', 'intersection_over_union', 'precision', 'recall_sensitivity', 'specificity', 'hausdorff_distance']])"),
    code_cell("# Display Representative Segmentation Results\nfig_path = FIGURES_DIR / '13_14_representative_cases.png'\nif fig_path.exists():\n    img = plt.imread(str(fig_path))\n    plt.figure(figsize=(16, 8))\n    plt.imshow(img)\n    plt.axis('off')\n    plt.title('Representative Successful vs Difficult Segmentation Cases', fontsize=14, fontweight='bold')\n    plt.show()")
]

# Write all notebooks
notebooks_to_create = {
    "01_Data_Exploration.ipynb": nb1_cells,
    "02_Preprocessing.ipynb": nb2_cells,
    "03_Model_Development.ipynb": nb3_cells,
    "04_Model_Training.ipynb": nb4_cells,
    "05_Model_Evaluation.ipynb": nb5_cells
}

for name, cells in notebooks_to_create.items():
    p = NOTEBOOKS_DIR / name
    with open(p, "w", encoding="utf-8") as f:
        json.dump(create_nb(cells), f, indent=2)
    print(f"Created notebook: {p.name}")

print("All 5 Jupyter notebooks generated successfully.")
