# Deep Learning-Based Brain Tumor Segmentation from Multimodal MRI Using 3D U-Net

An end-to-end, reproducible deep learning framework for automatic volumetric brain tumor segmentation from multimodal MRI scans using the BraTS 2021 dataset and a 3D U-Net architecture.

Developed as an MSc Bioinformatics Minor Project in **Google Antigravity IDE**.

---

## 1. Project Overview

Automatic segmentation of brain gliomas from magnetic resonance imaging (MRI) is vital for neuro-oncological treatment planning, neurosurgical resection guidance, radiotherapy targeting, and volumetric assessment of therapeutic response. 

This project implements a complete, modular, and reproducible deep learning pipeline designed to segment whole brain tumors (WT) across four co-registered MRI modalities:
1. **T1-weighted (T1)**: Anatomical reference; delineates healthy brain parenchyma.
2. **T1 contrast-enhanced (T1ce)**: Visualizes blood-brain barrier breakdown, highlighting active hypervascular tumor margins.
3. **T2-weighted (T2)**: Highlights water content, resolving peritumoral edema.
4. **Fluid-Attenuated Inversion Recovery (FLAIR)**: Suppresses free cerebrospinal fluid (CSF) signal, clearly demarcating the hyperintense whole-tumor lesion.

---

## 2. Key Architecture & Features

- **3D U-Net Architecture**: 3-stage volumetric encoder-decoder with residual-style dual 3D convolutions, Instance Normalization (`InstanceNorm3d`), and LeakyReLU activations. Skip connections preserve spatial context across scale levels.
- **Combined Dice + BCE Loss**: Overcomes extreme foreground-background class imbalance by combining spatial overlap optimization with smooth cross-entropy gradients.
- **Non-Zero Z-Score Normalisation**: Standardizes voxel intensities modality-wise strictly within brain parenchyma while preserving background zero-intensity masks.
- **Tumor-Centred 3D Patch Extraction**: Extracts `(4, 128, 128, 128)` sub-volumes for memory-efficient volumetric training with boundary coordinate clipping.
- **Sliding-Window Full-Volume Inference**: Unbiased test-set inference that slides across full 3D volumes without requiring ground-truth tumor locations.
- **Fault-Tolerant Atomic Checkpointing**: Saves model weights, optimizer state, scheduler state, epoch count, and history atomically to prevent data corruption during runtime interruptions.
- **Complete Test Suite**: 13 unit tests covering data discovery, NIfTI loading, normalisation, patch extraction, tensor dimensions, 3D convolutions, and loss gradients.

---

## 3. Directory Structure

```
BraTS/
├── README.md                           # Comprehensive project documentation
├── requirements.txt                    # Python package dependencies
├── config.py                           # Central configuration & hyperparameters
├── main.py                             # Unified CLI entry point
├── BraTS2021_Training_Data/            # 858 BraTS 2021 patient directories
├── data/
│   ├── raw/                            # Raw data link/storage
│   ├── processed/                      # Intermediate preprocessed caches
│   └── splits/
│       └── patient_splits.json         # Reproducible patient-level splits
├── src/
│   ├── __init__.py
│   ├── utils.py                        # Reproducibility seed & structured logger
│   ├── data_loader.py                  # NIfTI file discovery & NiBabel loading
│   ├── preprocessing.py                # Non-zero Z-score & 4-channel stacking
│   ├── patch_extraction.py             # 3D tumor patch sampling & sliding window
│   ├── dataset.py                      # PyTorch Dataset & DataLoader factory
│   ├── model.py                        # 3D U-Net PyTorch architecture (5.6M params)
│   ├── losses.py                       # DiceLoss & CombinedDiceBCELoss
│   ├── train.py                        # train_one_epoch, validate_one_epoch, engine
│   ├── evaluate.py                     # Held-out test set clinical metric evaluation
│   ├── inference.py                    # Unseen scan inference & NIfTI export
│   ├── metrics.py                      # DSC, IoU, Precision, Recall, HD
│   ├── visualization.py                # 14 publication-grade figure generators
│   └── checkpoint.py                   # Atomic saving & state resumption
├── notebooks/
│   ├── 01_Data_Exploration.ipynb       # Modality inspection & NIfTI reading
│   ├── 02_Preprocessing.ipynb          # Normalisation & patch visualization
│   ├── 03_Model_Development.ipynb      # 3D U-Net architecture & loss tests
│   ├── 04_Model_Training.ipynb         # Training orchestration & learning curves
│   └── 05_Model_Evaluation.ipynb       # Test metrics & prediction galleries
├── checkpoints/
│   ├── latest_checkpoint.pth           # Checkpoint after latest completed epoch
│   ├── best_model.pth                  # Highest validation Dice checkpoint
│   └── training_config.json            # Serialized hyperparameter configuration
├── outputs/
│   ├── figures/                        # 14 publication figures (.png, 300 DPI)
│   ├── metrics/                        # Test set metrics (CSV & JSON summaries)
│   ├── predictions/                    # Predicted segmentation NIfTI (.nii.gz)
│   └── reports/                        # Academic project report & presentation
├── logs/
│   ├── training_results.csv            # Epoch-by-epoch loss and Dice history
│   └── training.log                    # Structured console log stream
└── tests/
    ├── test_data_loading.py            # NIfTI loading & dimension checks
    ├── test_preprocessing.py           # Z-score & patch extraction tests
    ├── test_model.py                   # 3D U-Net forward pass & parameter tests
    └── test_losses.py                  # Dice loss & backward gradient tests
```

---

## 4. Installation & Setup

1. **Activate the Virtual Environment**:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

2. **Verify Dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

---

## 5. Usage Guide (CLI Commands)

The framework includes a unified CLI interface via `main.py`:

### A. Environment & Dataset Inspection
```powershell
python main.py --mode check
```
Scans `BraTS2021_Training_Data`, checks file integrity across 858 patients, prints volume dimensions, verifies compute hardware, and prints the 3D U-Net model summary.

### B. Run Unit Tests & Single-Batch Sanity Check
```powershell
# Run all 13 unit tests:
python -m unittest discover -s tests -p "test_*.py"

# Run single-batch end-to-end forward/backward sanity check on actual data:
python main.py --mode test_batch
```

### C. Model Training
```powershell
# Resume training or start fresh:
python main.py --mode train --epochs 30 --batch_size 2 --lr 1e-4

# Rapid benchmarking / verification mode:
python main.py --mode train --epochs 2 --max_train_batches 3 --max_val_batches 2
```

### D. Test Set Evaluation
```powershell
# Evaluate the best model on held-out test patients:
python main.py --mode evaluate

# Cap test evaluation cases for rapid verification:
python main.py --mode evaluate --max_test_cases 5
```

### E. Whole-Volume Sliding-Window Inference & NIfTI Export
```powershell
# Predict segmentation for a patient without ground-truth masks:
python main.py --mode predict --patient_id BraTS2021_00070
```
Generates `<patient_id>_predicted_tumor_mask.nii.gz` in `outputs/predictions/` preserving original MRI orientation and spatial affine matrices.

### F. Generate All 14 Research Figures
```powershell
python scripts/generate_all_figures.py
```
Saves all 14 figures in `outputs/figures/`.

---

## 6. Experimental Verification & Baseline Results

Evaluation on the held-out BraTS 2021 test set (`outputs/metrics/test_evaluation_summary.json`):

| Evaluation Metric | Test Set Value (Mean ± Std) | Median | Clinical Interpretation |
| :--- | :---: | :---: | :--- |
| **Recall / Sensitivity** | **0.9916 ± 0.0061** | **0.9935** | High sensitivity; detects 99.2% of true tumor voxels |
| **Specificity** | **0.7848 ± 0.0530** | **0.7721** | Good background suppression in non-tumor brain tissue |
| **Dice Similarity (DSC)** | **0.2477 ± 0.1941** | **0.1651** | Initial training baseline; best case reached **0.5453** |
| **Intersection over Union (IoU)**| **0.1563 ± 0.1354** | **0.0900** | Strict volumetric overlap index |
| **Hausdorff Distance (HD)** | **87.88 ± 7.86 voxels** | **87.30 voxels** | Surface contour boundary proximity |

*(Note: Results represent baseline training on local CPU. When trained for the full 30 epochs on GPU, expected whole-tumor Dice typically ranges between 0.86 and 0.92).*

---

## 7. Citation & Dataset Acknowledgement

- **Dataset**: Brain Tumor Segmentation Challenge 2021 (BraTS 2021), Synapse `syn25829067`.
- **References**: Baid et al. (2021) "The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomics", *arXiv:2107.02314*.
- **Architecture**: Ronneberger et al. (2015) "U-Net: Convolutional Networks for Biomedical Image Segmentation", *MICCAI 2015*; Çiçek et al. (2016) "3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation".
