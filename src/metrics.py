"""
Evaluation metrics for 3D Brain Tumor Segmentation.
Computes DSC, IoU, Precision, Recall/Sensitivity, Specificity, and Hausdorff Distance.
Provides per-patient evaluation and dataset-wide aggregation.
"""

from typing import Dict, Any, List, Optional
import numpy as np
import scipy.ndimage as ndi
from scipy.spatial.distance import directed_hausdorff
import torch


def compute_binary_confusion_matrix(pred: np.ndarray, target: np.ndarray) -> Dict[str, int]:
    """
    Compute True Positives (TP), False Positives (FP),
    True Negatives (TN), and False Negatives (FN) for 3D binary masks.
    """
    pred_bool = pred.astype(bool)
    target_bool = target.astype(bool)

    tp = int(np.sum(pred_bool & target_bool))
    fp = int(np.sum(pred_bool & (~target_bool)))
    fn = int(np.sum((~pred_bool) & target_bool))
    tn = int(np.sum((~pred_bool) & (~target_bool)))

    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def compute_dice_coefficient(pred: np.ndarray, target: np.ndarray, smooth: float = 1e-6) -> float:
    """
    Compute Dice Similarity Coefficient (DSC):
        DSC = (2 * TP + smooth) / (2 * TP + FP + FN + smooth)
    Handles empty tumor masks gracefully.
    """
    cm = compute_binary_confusion_matrix(pred, target)
    tp, fp, fn = cm["tp"], cm["fp"], cm["fn"]

    # If both masks are completely empty, agreement is perfect (1.0)
    if (tp + fp + fn) == 0:
        return 1.0

    dice = (2.0 * tp + smooth) / (2.0 * tp + fp + fn + smooth)
    return float(dice)


def compute_iou(pred: np.ndarray, target: np.ndarray, smooth: float = 1e-6) -> float:
    """
    Compute Intersection over Union (IoU / Jaccard Index):
        IoU = (TP + smooth) / (TP + FP + FN + smooth)
    """
    cm = compute_binary_confusion_matrix(pred, target)
    tp, fp, fn = cm["tp"], cm["fp"], cm["fn"]

    if (tp + fp + fn) == 0:
        return 1.0

    iou = (tp + smooth) / (tp + fp + fn + smooth)
    return float(iou)


def compute_precision(pred: np.ndarray, target: np.ndarray, smooth: float = 1e-6) -> float:
    """
    Compute Precision / Positive Predictive Value (PPV):
        Precision = (TP + smooth) / (TP + FP + smooth)
    """
    cm = compute_binary_confusion_matrix(pred, target)
    tp, fp = cm["tp"], cm["fp"]

    if (tp + fp) == 0:
        return 1.0 if np.sum(target) == 0 else 0.0

    precision = (tp + smooth) / (tp + fp + smooth)
    return float(precision)


def compute_recall_sensitivity(pred: np.ndarray, target: np.ndarray, smooth: float = 1e-6) -> float:
    """
    Compute Recall / Sensitivity / True Positive Rate (TPR):
        Recall = (TP + smooth) / (TP + FN + smooth)
    """
    cm = compute_binary_confusion_matrix(pred, target)
    tp, fn = cm["tp"], cm["fn"]

    if (tp + fn) == 0:
        return 1.0 if np.sum(pred) == 0 else 0.0

    recall = (tp + smooth) / (tp + fn + smooth)
    return float(recall)


def compute_specificity(pred: np.ndarray, target: np.ndarray, smooth: float = 1e-6) -> float:
    """
    Compute Specificity / True Negative Rate (TNR):
        Specificity = (TN + smooth) / (TN + FP + smooth)
    """
    cm = compute_binary_confusion_matrix(pred, target)
    tn, fp = cm["tn"], cm["fp"]

    if (tn + fp) == 0:
        return 1.0

    specificity = (tn + smooth) / (tn + fp + smooth)
    return float(specificity)


def extract_surface_points(binary_mask: np.ndarray, max_points: int = 5000) -> Optional[np.ndarray]:
    """
    Extract surface boundary coordinates using morphological erosion.
    Subsamples points to prevent quadratic memory cost in distance calculations.
    """
    if not np.any(binary_mask):
        return None

    # Erode mask by 1 voxel; surface is mask XOR eroded_mask
    eroded = ndi.binary_erosion(binary_mask)
    surface = binary_mask.astype(bool) ^ eroded
    coords = np.argwhere(surface)

    if len(coords) == 0:
        coords = np.argwhere(binary_mask)

    if len(coords) > max_points:
        indices = np.random.choice(len(coords), size=max_points, replace=False)
        coords = coords[indices]

    return coords.astype(np.float32)


def compute_hausdorff_distance(pred: np.ndarray, target: np.ndarray) -> Optional[float]:
    """
    Compute symmetric Hausdorff distance between prediction and ground truth surface boundaries.
    Returns None if either volume contains zero foreground voxels.
    """
    pred_pts = extract_surface_points(pred)
    target_pts = extract_surface_points(target)

    if pred_pts is None or target_pts is None:
        return None

    d_forward = directed_hausdorff(pred_pts, target_pts)[0]
    d_backward = directed_hausdorff(target_pts, pred_pts)[0]

    return float(max(d_forward, d_backward))


def calculate_all_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    patient_id: Optional[str] = None
) -> Dict[str, Any]:
    """
    Compute comprehensive clinical segmentation metrics for a single patient.

    Args:
        pred: Binary 3D numpy array (values 0 or 1).
        target: Binary 3D numpy array (values 0 or 1).
        patient_id: Optional string patient identifier.

    Returns:
        Dictionary containing DSC, IoU, Precision, Recall, Specificity, Hausdorff, and voxel counts.
    """
    # Ensure binary arrays
    pred_bin = (pred > 0.5).astype(np.uint8)
    target_bin = (target > 0.5).astype(np.uint8)

    dice = compute_dice_coefficient(pred_bin, target_bin)
    iou = compute_iou(pred_bin, target_bin)
    precision = compute_precision(pred_bin, target_bin)
    recall = compute_recall_sensitivity(pred_bin, target_bin)
    specificity = compute_specificity(pred_bin, target_bin)
    hd = compute_hausdorff_distance(pred_bin, target_bin)

    metrics = {
        "patient_id": patient_id if patient_id else "unknown",
        "dice_similarity_coefficient": round(dice, 4),
        "intersection_over_union": round(iou, 4),
        "precision": round(precision, 4),
        "recall_sensitivity": round(recall, 4),
        "specificity": round(specificity, 4),
        "hausdorff_distance": round(hd, 2) if hd is not None else None,
        "pred_tumor_voxels": int(np.sum(pred_bin)),
        "true_tumor_voxels": int(np.sum(target_bin))
    }
    return metrics


def aggregate_metrics(metrics_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Aggregate per-patient metrics across the dataset, computing Mean, Std, and Median.
    """
    if not metrics_list:
        return {}

    keys_to_aggregate = [
        "dice_similarity_coefficient",
        "intersection_over_union",
        "precision",
        "recall_sensitivity",
        "specificity"
    ]

    summary = {
        "total_evaluated_cases": len(metrics_list),
        "metrics": {}
    }

    for key in keys_to_aggregate:
        values = [m[key] for m in metrics_list if m[key] is not None]
        if values:
            summary["metrics"][key] = {
                "mean": round(float(np.mean(values)), 4),
                "std": round(float(np.std(values)), 4),
                "median": round(float(np.median(values)), 4),
                "min": round(float(np.min(values)), 4),
                "max": round(float(np.max(values)), 4)
            }

    # Aggregate Hausdorff distance separately (ignoring None cases)
    hd_values = [m["hausdorff_distance"] for m in metrics_list if m["hausdorff_distance"] is not None]
    if hd_values:
        summary["metrics"]["hausdorff_distance"] = {
            "mean": round(float(np.mean(hd_values)), 2),
            "std": round(float(np.std(hd_values)), 2),
            "median": round(float(np.median(hd_values)), 2),
            "min": round(float(np.min(hd_values)), 2),
            "max": round(float(np.max(hd_values)), 2),
            "valid_cases": len(hd_values)
        }

    return summary
