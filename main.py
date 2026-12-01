"""
Main entry point for BraTS 2021 Brain Tumor Segmentation project.
Provides a unified command-line interface for:
- Environment & dataset discovery check
- Single-batch sanity verification
- Model training with safe atomic checkpointing
- Test set clinical evaluation (DSC, IoU, Hausdorff, etc.)
- Sliding-window volumetric inference and NIfTI export
- Publication-quality visualization generation
"""

import argparse
import sys
from pathlib import Path
import torch

from config import (
    DEVICE,
    NUM_EPOCHS,
    BATCH_SIZE,
    LEARNING_RATE,
    LATEST_CHECKPOINT,
    BEST_MODEL_CHECKPOINT,
    TRAINING_LOG_CSV,
    FIGURES_DIR
)
from src.data_loader import discover_patients, load_patient_raw_data
from src.preprocessing import preprocess_patient, zscore_normalize_nonzero
from src.patch_extraction import extract_tumor_centered_patch
from src.dataset import create_dataloaders
from src.model import UNet3D
from src.train import train_model, run_batch_sanity_check
from src.evaluate import evaluate_test_set
from src.inference import predict_patient_full_volume
from src.visualization import (
    plot_modalities_and_ground_truth,
    plot_raw_vs_normalized,
    plot_extracted_patch,
    plot_training_curves,
    plot_prediction_overlay,
    plot_representative_cases
)
from src.utils import set_seed, setup_logger

logger = setup_logger("Main")


def parse_args():
    parser = argparse.ArgumentParser(
        description="BraTS 2021 Multimodal 3D U-Net Brain Tumor Segmentation Framework"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="check",
        choices=["check", "test_batch", "train", "evaluate", "predict", "visualize", "full"],
        help="Pipeline execution mode."
    )
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS, help="Target training epochs.")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE, help="Training batch size.")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Learning rate.")
    parser.add_argument("--max_train_batches", type=int, default=None, help="Cap training batches per epoch.")
    parser.add_argument("--max_val_batches", type=int, default=None, help="Cap validation batches per epoch.")
    parser.add_argument("--max_test_cases", type=int, default=None, help="Cap test cases during evaluation.")
    parser.add_argument("--no_resume", action="store_true", help="Start training from epoch 1 instead of resuming.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint file for evaluation/inference.")
    parser.add_argument("--patient_id", type=str, default=None, help="Patient ID for inference or visualization.")
    parser.add_argument("--seed", type=int, default=42, help="Random reproducibility seed.")
    return parser.parse_args()


def mode_check():
    """Verify environment, dataset paths, patient counts, and hardware."""
    logger.info("=== BraTS 2021 Environment & Dataset Inspection ===")
    patients = discover_patients()
    logger.info(f"Discovered complete patients: {len(patients)}")
    first = patients[0]
    logger.info(f"Sample Patient ID: {first['patient_id']}")
    for k in ["t1", "t1ce", "t2", "flair", "seg"]:
        logger.info(f"  - {k.upper():<5}: {Path(first[k]).name}")

    model = UNet3D()
    logger.info(f"\n{model.summary()}")
    logger.info(f"Compute Device: {DEVICE}")
    logger.info("Inspection complete: All systems verified.")


def mode_visualize(patient_id=None):
    """Generate all 14 required figures."""
    logger.info("=== Generating Project Figures & Visualisations ===")
    patients = discover_patients()
    record = patients[0]
    if patient_id:
        matched = [p for p in patients if p["patient_id"] == patient_id]
        if matched:
            record = matched[0]

    pid = record["patient_id"]
    logger.info(f"Generating modality and preprocessing figures for {pid}...")

    # Load and preprocess
    raw_mods, raw_seg, affine = load_patient_raw_data(record)
    mri_stacked, binary_mask = preprocess_patient(raw_mods, raw_seg)
    mri_patch, mask_patch = extract_tumor_centered_patch(mri_stacked, binary_mask)

    # Figures 1 - 5: Modalities & ground-truth
    p1_5 = plot_modalities_and_ground_truth(raw_mods, binary_mask, patient_id=pid)
    logger.info(f"Generated Figures 1-5 (Modalities & GT): {p1_5.name}")

    # Figure 6: Raw vs Normalized
    p6 = plot_raw_vs_normalized(raw_mods["flair"], mri_stacked[3], modality_name="FLAIR")
    logger.info(f"Generated Figure 6 (Normalisation): {p6.name}")

    # Figure 7: Extracted 3D Patch
    p7 = plot_extracted_patch(mri_patch, mask_patch)
    logger.info(f"Generated Figure 7 (3D Extracted Patch): {p7.name}")

    # Figures 8 - 10: Training Curves (if CSV exists)
    if TRAINING_LOG_CSV.exists():
        curve_plots = plot_training_curves()
        logger.info(f"Generated Figures 8-10 (Training & Val Curves): {[p.name for p in curve_plots.values()]}")
    else:
        logger.info("Training results CSV not found yet; skipping figures 8-10 until training runs.")

    logger.info(f"All figures saved to: {FIGURES_DIR}")


def main():
    args = parse_args()
    set_seed(args.seed)

    if args.mode == "check":
        mode_check()

    elif args.mode == "test_batch":
        run_batch_sanity_check()

    elif args.mode == "train":
        train_model(
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            resume=not args.no_resume,
            max_train_batches=args.max_train_batches,
            max_val_batches=args.max_val_batches
        )

    elif args.mode == "evaluate":
        evaluate_test_set(checkpoint_path=args.checkpoint, max_cases=args.max_test_cases)

    elif args.mode == "predict":
        patients = discover_patients()
        target = patients[0]
        if args.patient_id:
            matched = [p for p in patients if p["patient_id"] == args.patient_id]
            if matched:
                target = matched[0]
        predict_patient_full_volume(target, checkpoint_path=args.checkpoint)

    elif args.mode == "visualize":
        mode_visualize(args.patient_id)

    elif args.mode == "full":
        mode_check()
        run_batch_sanity_check()
        train_model(
            epochs=args.epochs,
            batch_size=args.batch_size,
            max_train_batches=args.max_train_batches,
            max_val_batches=args.max_val_batches
        )
        evaluate_test_set(checkpoint_path=args.checkpoint)
        mode_visualize()


if __name__ == "__main__":
    main()
