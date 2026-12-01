"""
Evaluation engine for BraTS 2021 Brain Tumor Segmentation.
Evaluates the best trained 3D U-Net checkpoint on the held-out test set,
computing clinical metrics (DSC, IoU, Precision, Recall, Specificity, Hausdorff Distance).
"""

import json
from pathlib import Path
from typing import Dict, Any, List, Optional
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from config import (
    DEVICE,
    BEST_MODEL_CHECKPOINT,
    LATEST_CHECKPOINT,
    METRICS_DIR,
    SIGMOID_THRESHOLD
)
from src.model import UNet3D
from src.checkpoint import load_checkpoint
from src.dataset import create_dataloaders
from src.metrics import calculate_all_metrics, aggregate_metrics
from src.utils import setup_logger

logger = setup_logger("Evaluation")


def evaluate_test_set(
    checkpoint_path: Optional[Path] = None,
    device: Optional[torch.device] = None,
    output_dir: Optional[Path] = None,
    threshold: float = SIGMOID_THRESHOLD,
    max_cases: Optional[int] = None
) -> Dict[str, Any]:
    """
    Evaluate the best trained model on the held-out test set.

    Args:
        checkpoint_path: Path to best_model.pth.
        device: Torch device (CPU or CUDA).
        output_dir: Target directory for saving JSON/CSV metrics.
        threshold: Sigmoid probability threshold (0.5).
        max_cases: Optional limit on test cases to evaluate.

    Returns:
        Dictionary containing overall summary and per-patient metrics.
    """
    device = device if device else DEVICE
    output_dir = Path(output_dir) if output_dir else METRICS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    # Resolve checkpoint path
    if checkpoint_path is None:
        if BEST_MODEL_CHECKPOINT.exists():
            checkpoint_path = BEST_MODEL_CHECKPOINT
        elif LATEST_CHECKPOINT.exists():
            checkpoint_path = LATEST_CHECKPOINT
        else:
            raise FileNotFoundError(
                f"[Evaluation Error] No checkpoint found at {BEST_MODEL_CHECKPOINT} or {LATEST_CHECKPOINT}. "
                "Train the model first."
            )

    logger.info(f"Loading checkpoint for evaluation: {checkpoint_path}")
    model = UNet3D().to(device)
    load_checkpoint(checkpoint_path, model, device=device)
    model.eval()

    # Load test dataloader
    _, _, test_loader, splits = create_dataloaders(batch_size=1)
    logger.info(f"Evaluating {len(test_loader)} test cases on {device}...")

    patient_metrics_list = []

    with torch.no_grad():
        for idx, (images, masks, pids) in enumerate(tqdm(test_loader, desc="Testing")):
            if max_cases is not None and idx >= max_cases:
                break

            images = images.to(device)
            patient_id = pids[0]

            logits = model(images)
            probs = torch.sigmoid(logits)
            pred_binary = (probs > threshold).float().squeeze().cpu().numpy()
            target_binary = masks.squeeze().numpy()

            metrics = calculate_all_metrics(
                pred=pred_binary,
                target=target_binary,
                patient_id=patient_id
            )
            patient_metrics_list.append(metrics)

    # Compute aggregate statistics
    summary = aggregate_metrics(patient_metrics_list)
    summary["checkpoint_evaluated"] = str(checkpoint_path.name)
    summary["threshold"] = threshold

    # Save per-patient metrics
    df_patients = pd.DataFrame(patient_metrics_list)
    csv_patient_path = output_dir / "test_patients_metrics.csv"
    df_patients.to_csv(csv_patient_path, index=False)

    # Save aggregated summary
    json_summary_path = output_dir / "test_evaluation_summary.json"
    with open(json_summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    logger.info("\n================ TEST SET EVALUATION SUMMARY ================")
    for metric_name, stats in summary.get("metrics", {}).items():
        if isinstance(stats, dict) and "mean" in stats:
            logger.info(f"  {metric_name:<30}: Mean={stats['mean']:.4f} ± {stats['std']:.4f} (Median={stats['median']:.4f})")
    logger.info("=============================================================")
    logger.info(f"Results successfully saved to:\n  - {csv_patient_path}\n  - {json_summary_path}")

    return {
        "summary": summary,
        "patients": patient_metrics_list,
        "csv_path": str(csv_patient_path),
        "json_path": str(json_summary_path)
    }
