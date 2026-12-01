"""
Atomic Checkpointing and Resumption module for BraTS 2021 3D U-Net Training.
Guarantees fault-tolerant training recovery across interruptions, Colab disconnects,
and runtime restarts without data corruption.
"""

import os
import json
import shutil
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from config import (
    CHECKPOINT_DIR,
    LATEST_CHECKPOINT,
    BEST_MODEL_CHECKPOINT,
    TRAINING_LOG_CSV,
    TRAINING_CONFIG_JSON,
    get_config_dict
)


def save_checkpoint_atomic(
    state: Dict[str, Any],
    file_path: Path,
    is_best: bool = False,
    best_file_path: Optional[Path] = None
) -> None:
    """
    Save checkpoint dictionary atomically using a temporary file and atomic replace.
    Prevents file corruption if execution is aborted mid-write.

    Args:
        state: Dictionary holding model, optimizer, scheduler, epoch, and metric states.
        file_path: Target path for the checkpoint (e.g. latest_checkpoint.pth).
        is_best: Whether this checkpoint achieved the highest validation Dice score.
        best_file_path: Target path for the best model (e.g. best_model.pth).
    """
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = file_path.with_suffix(".tmp")

    # Write to temporary file first
    torch.save(state, tmp_path)

    # Atomic replace
    os.replace(tmp_path, file_path)

    # If this is the best performing model, copy atomically to best_model.pth
    if is_best:
        best_file_path = Path(best_file_path) if best_file_path else BEST_MODEL_CHECKPOINT
        best_tmp = best_file_path.with_suffix(".tmp")
        shutil.copy2(file_path, best_tmp)
        os.replace(best_tmp, best_file_path)


def save_training_config(config_dict: Optional[Dict[str, Any]] = None, config_path: Optional[Path] = None) -> None:
    """Save serializable training configuration as JSON."""
    config_dict = config_dict if config_dict else get_config_dict()
    config_path = Path(config_path) if config_path else TRAINING_CONFIG_JSON
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config_dict, f, indent=4)


def append_history_csv(
    epoch: int,
    train_loss: float,
    train_dice: float,
    train_bce: float,
    val_loss: float,
    val_dice: float,
    val_bce: float,
    lr: float,
    csv_path: Optional[Path] = None
) -> pd.DataFrame:
    """
    Append an epoch's metrics to training_results.csv.
    """
    csv_path = Path(csv_path) if csv_path else TRAINING_LOG_CSV
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    row = {
        "epoch": epoch,
        "train_loss": train_loss,
        "train_dice_loss": train_dice,
        "train_bce_loss": train_bce,
        "val_loss": val_loss,
        "val_dice": val_dice,
        "val_bce_loss": val_bce,
        "learning_rate": lr
    }

    df_row = pd.DataFrame([row])
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        # Avoid duplicate epoch entries if resuming from an interrupted mid-epoch
        df = df[df["epoch"] < epoch]
        df = pd.concat([df, df_row], ignore_index=True)
    else:
        df = df_row

    df.to_csv(csv_path, index=False)
    return df


def load_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    optimizer: Optional[optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    device: Optional[torch.device] = None
) -> Tuple[int, float, Dict[str, Any]]:
    """
    Load saved checkpoint and restore exact model weights, optimizer, and scheduler states.

    Args:
        checkpoint_path: Path to .pth checkpoint file.
        model: UNet3D instance.
        optimizer: AdamW optimizer instance (optional).
        scheduler: CosineAnnealingLR instance (optional).
        device: Target torch device.

    Returns:
        Tuple of (start_epoch, best_val_dice, checkpoint_dict).
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"[Checkpoint Error] No checkpoint found at: {checkpoint_path}. "
            "Cannot resume. Training must start from epoch 1."
        )

    map_location = device if device else torch.device("cpu")
    checkpoint = torch.load(checkpoint_path, map_location=map_location)

    # 1. Restore model parameters
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        # Fallback if checkpoint only saved model weights
        model.load_state_dict(checkpoint)
        print("[Checkpoint Info] Loaded weights-only checkpoint. Optimizer/scheduler states not found.")
        return 1, 0.0, checkpoint

    # 2. Restore optimizer state if provided
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    # 3. Restore scheduler state if provided
    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    start_epoch = checkpoint.get("epoch", 0) + 1
    best_val_dice = checkpoint.get("best_val_dice", 0.0)

    print(
        f"[Checkpoint Restored] Successfully restored from {checkpoint_path.name} "
        f"(Last completed epoch: {checkpoint.get('epoch', 0)}, Best Val Dice: {best_val_dice:.4f}). "
        f"Resuming training at Epoch {start_epoch}."
    )
    return start_epoch, best_val_dice, checkpoint
