"""
Configuration module for BraTS 2021 Brain Tumor Segmentation.
Centralizes all experimental hyperparameters, paths, hardware detection,
and reproducibility seeds.
"""

import os
from pathlib import Path
import torch
import warnings

# ==============================================================================
# PROJECT ROOT & PATHS
# ==============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent

# Check potential dataset locations:
# 1. Environment variable BRATS_DATA_DIR
# 2. Local folder BraTS2021_Training_Data
# 3. data/raw/BraTS2021_Training_Data
# 4. Fallback Kaggle / Colab paths
DEFAULT_DATA_DIR = PROJECT_ROOT / "BraTS2021_Training_Data"
if not DEFAULT_DATA_DIR.exists():
    ALT_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "BraTS2021_Training_Data"
    if ALT_DATA_DIR.exists():
        DEFAULT_DATA_DIR = ALT_DATA_DIR
    elif Path("/content/BraTS2021_Training_Data").exists():
        DEFAULT_DATA_DIR = Path("/content/BraTS2021_Training_Data")
    elif Path("/kaggle/input/brats2021-training-data").exists():
        DEFAULT_DATA_DIR = Path("/kaggle/input/brats2021-training-data")

DATASET_DIR = Path(os.environ.get("BRATS_DATA_DIR", str(DEFAULT_DATA_DIR)))

DATA_DIR = PROJECT_ROOT / "data"
SPLITS_DIR = DATA_DIR / "splits"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
METRICS_DIR = OUTPUT_DIR / "metrics"
PREDICTIONS_DIR = OUTPUT_DIR / "predictions"
REPORTS_DIR = OUTPUT_DIR / "reports"
LOGS_DIR = PROJECT_ROOT / "logs"

# Ensure all persistent directories exist
for path in [SPLITS_DIR, PROCESSED_DATA_DIR, CHECKPOINT_DIR, FIGURES_DIR, METRICS_DIR, PREDICTIONS_DIR, REPORTS_DIR, LOGS_DIR]:
    path.mkdir(parents=True, exist_ok=True)

SPLITS_FILE = SPLITS_DIR / "patient_splits.json"
LATEST_CHECKPOINT = CHECKPOINT_DIR / "latest_checkpoint.pth"
BEST_MODEL_CHECKPOINT = CHECKPOINT_DIR / "best_model.pth"
TRAINING_LOG_CSV = LOGS_DIR / "training_results.csv"
TRAINING_CONFIG_JSON = CHECKPOINT_DIR / "training_config.json"
TRAINING_LOG_FILE = LOGS_DIR / "training.log"

# ==============================================================================
# DATASET SPECIFICATIONS
# ==============================================================================
MODALITIES = ["t1", "t1ce", "t2", "flair"]
NUM_MODALITIES = 4
ORIGINAL_VOLUME_SHAPE = (240, 240, 155)  # Expected nominal shape (Height, Width, Depth)
PATCH_SIZE = (128, 128, 128)             # 3D sub-volume patch size
IN_CHANNELS = 4                          # 4 MRI modalities
OUT_CHANNELS = 1                         # Binary whole tumor mask (0 = Background, 1 = Tumor)

# Split ratios: Train 70%, Validation 15%, Test 15%
SPLIT_RATIOS = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15
}

RANDOM_SEED = 42

# ==============================================================================
# HARDWARE CONFIGURATION
# ==============================================================================
def get_device():
    """Detect available accelerator and return torch.device."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        device_name = torch.cuda.get_device_name(0)
        gpu_count = torch.cuda.device_count()
        print(f"[Hardware] GPU detected: {device_name} ({gpu_count} device(s) available). Using CUDA.")
    else:
        device = torch.device("cpu")
        warnings.warn(
            "[Hardware WARNING] No CUDA-enabled GPU detected! Running on CPU. "
            "For full 30-epoch training on 858+ patients, a GPU (e.g. Tesla T4 on Colab or Kaggle) is strongly recommended. "
            "Local CPU execution is suitable for pipeline verification, testing, and single-batch benchmarks."
        )
    return device

DEVICE = get_device()

# ==============================================================================
# MODEL HYPERPARAMETERS
# ==============================================================================
ENCODER_CHANNELS = [32, 64, 128]
BOTTLENECK_CHANNELS = 256
DECODER_CHANNELS = [128, 64, 32]
LEAKY_RELU_SLOPE = 0.01

# ==============================================================================
# TRAINING HYPERPARAMETERS
# ==============================================================================
BATCH_SIZE = 2
NUM_WORKERS = 0  # 0 is safe across Windows multiprocessing; increase on Linux
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
NUM_EPOCHS = 30
T_MAX = 30
MIN_LR = 1e-6
DICE_SMOOTH = 1e-6
SIGMOID_THRESHOLD = 0.5
USE_AMP = torch.cuda.is_available()  # Automatic Mixed Precision enabled only when CUDA is available
GRADIENT_ACCUMULATION_STEPS = 1

# ==============================================================================
# DICTIONARY EXPORT FOR LOGGING & SERIALIZATION
# ==============================================================================
def get_config_dict():
    """Return serializable dictionary of all configuration parameters."""
    return {
        "dataset_dir": str(DATASET_DIR),
        "modalities": MODALITIES,
        "original_volume_shape": ORIGINAL_VOLUME_SHAPE,
        "patch_size": PATCH_SIZE,
        "in_channels": IN_CHANNELS,
        "out_channels": OUT_CHANNELS,
        "split_ratios": SPLIT_RATIOS,
        "random_seed": RANDOM_SEED,
        "device": str(DEVICE),
        "encoder_channels": ENCODER_CHANNELS,
        "bottleneck_channels": BOTTLENECK_CHANNELS,
        "decoder_channels": DECODER_CHANNELS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "num_epochs": NUM_EPOCHS,
        "t_max": T_MAX,
        "min_lr": MIN_LR,
        "dice_smooth": DICE_SMOOTH,
        "sigmoid_threshold": SIGMOID_THRESHOLD,
        "use_amp": USE_AMP,
        "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS
    }
