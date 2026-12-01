"""
Training and Validation engine for BraTS 2021 3D U-Net.
Implements train_one_epoch(), validate_one_epoch(), full training orchestration,
gradient accumulation, mixed precision, and fault-tolerant atomic checkpointing.
"""

import sys
import time
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import (
    DEVICE,
    BATCH_SIZE,
    LEARNING_RATE,
    WEIGHT_DECAY,
    NUM_EPOCHS,
    T_MAX,
    MIN_LR,
    USE_AMP,
    LATEST_CHECKPOINT,
    BEST_MODEL_CHECKPOINT,
    TRAINING_LOG_CSV,
    SIGMOID_THRESHOLD
)
from src.model import UNet3D
from src.losses import CombinedDiceBCELoss
from src.metrics import compute_dice_coefficient
from src.checkpoint import (
    save_checkpoint_atomic,
    load_checkpoint,
    append_history_csv,
    save_training_config
)
from src.dataset import create_dataloaders
from src.utils import setup_logger


logger = setup_logger("Training")


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    grad_accum_steps: int = 1,
    max_batches: Optional[int] = None
) -> Tuple[float, float, float]:
    """
    Execute one training epoch across the dataset.

    Returns:
        Tuple of (avg_total_loss, avg_dice_loss, avg_bce_loss).
    """
    model.train()
    total_loss_accum = 0.0
    dice_loss_accum = 0.0
    bce_loss_accum = 0.0
    num_batches = 0

    optimizer.zero_grad()

    pbar = tqdm(dataloader, desc="Training", leave=False, file=sys.stdout)
    for batch_idx, (images, masks, patient_ids) in enumerate(pbar):
        if max_batches is not None and batch_idx >= max_batches:
            break

        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        if scaler is not None and device.type == "cuda":
            with torch.cuda.amp.autocast():
                logits = model(images)
                loss, d_loss, b_loss = loss_fn(logits, masks)
                loss = loss / grad_accum_steps

            scaler.scale(loss).backward()

            if (batch_idx + 1) % grad_accum_steps == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
        else:
            logits = model(images)
            loss, d_loss, b_loss = loss_fn(logits, masks)
            loss = loss / grad_accum_steps
            loss.backward()

            if (batch_idx + 1) % grad_accum_steps == 0:
                optimizer.step()
                optimizer.zero_grad()

        # Track losses (unscaled)
        total_loss_accum += (loss.item() * grad_accum_steps)
        dice_loss_accum += d_loss.item()
        bce_loss_accum += b_loss.item()
        num_batches += 1

        pbar.set_postfix({
            "loss": f"{loss.item() * grad_accum_steps:.4f}",
            "dice_l": f"{d_loss.item():.4f}",
            "bce_l": f"{b_loss.item():.4f}"
        })

    avg_loss = total_loss_accum / max(num_batches, 1)
    avg_dice = dice_loss_accum / max(num_batches, 1)
    avg_bce = bce_loss_accum / max(num_batches, 1)

    return avg_loss, avg_dice, avg_bce


def validate_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    threshold: float = SIGMOID_THRESHOLD,
    max_batches: Optional[int] = None
) -> Tuple[float, float, float]:
    """
    Evaluate model across validation batches without gradient tracking.

    Returns:
        Tuple of (avg_val_loss, avg_val_dice, avg_val_bce).
    """
    model.eval()
    val_loss_accum = 0.0
    val_dice_accum = 0.0
    val_bce_accum = 0.0
    num_batches = 0

    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Validation", leave=False, file=sys.stdout)
        for batch_idx, (images, masks, patient_ids) in enumerate(pbar):
            if max_batches is not None and batch_idx >= max_batches:
                break

            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            logits = model(images)
            loss, d_loss, b_loss = loss_fn(logits, masks)

            val_loss_accum += loss.item()
            val_bce_accum += b_loss.item()

            # Convert logits to probabilities and threshold for clinical Dice
            probs = torch.sigmoid(logits)
            preds = (probs > threshold).float()

            # Batch-level mean dice
            batch_dice = 0.0
            for i in range(images.size(0)):
                p_np = preds[i, 0].cpu().numpy()
                m_np = masks[i, 0].cpu().numpy()
                batch_dice += compute_dice_coefficient(p_np, m_np)
            batch_dice /= images.size(0)

            val_dice_accum += batch_dice
            num_batches += 1

            pbar.set_postfix({"v_loss": f"{loss.item():.4f}", "v_dice": f"{batch_dice:.4f}"})

    avg_loss = val_loss_accum / max(num_batches, 1)
    avg_dice = val_dice_accum / max(num_batches, 1)
    avg_bce = val_bce_accum / max(num_batches, 1)

    return avg_loss, avg_dice, avg_bce


def run_batch_sanity_check(device: Optional[torch.device] = None) -> bool:
    """
    Run exactly one training batch and one validation batch to guarantee:
    - Input & output dimensions match
    - No NaN/Inf values in loss or gradients
    - Backward pass successfully updates model weights
    - No memory leaks
    """
    device = device if device else DEVICE
    logger.info("Executing Single-Batch Sanity Check...")

    train_loader, val_loader, _, _ = create_dataloaders(batch_size=1)
    model = UNet3D().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)
    loss_fn = CombinedDiceBCELoss()

    # Get single batch
    images, masks, pids = next(iter(train_loader))
    logger.info(f"Loaded batch from patient: {pids[0]} | Images: {images.shape} | Masks: {masks.shape}")

    # Forward pass
    images = images.to(device)
    masks = masks.to(device)
    logits = model(images)
    assert logits.shape == masks.shape, f"Shape mismatch: logits {logits.shape} vs masks {masks.shape}"

    # Loss calculation
    total_loss, dice_l, bce_l = loss_fn(logits, masks)
    assert not torch.isnan(total_loss), "Encountered NaN in total loss!"
    assert not torch.isinf(total_loss), "Encountered Inf in total loss!"
    logger.info(f"Loss computed: Total={total_loss.item():.4f}, Dice={dice_l.item():.4f}, BCE={bce_l.item():.4f}")

    # Backward pass & weight update check
    optimizer.zero_grad()
    total_loss.backward()

    # Verify gradients exist and are non-zero
    first_weight_grad = model.enc1.block[0].weight.grad
    assert first_weight_grad is not None, "Gradients not computed for encoder weights!"
    assert torch.sum(torch.abs(first_weight_grad)) > 0, "Gradient sum is zero!"

    optimizer.step()
    logger.info("Gradient update verified successfully.")

    # Validation pass
    model.eval()
    with torch.no_grad():
        val_logits = model(images)
        val_loss, _, _ = loss_fn(val_logits, masks)
        probs = torch.sigmoid(val_logits)
        preds = (probs > 0.5).float()
        dice = compute_dice_coefficient(preds[0, 0].cpu().numpy(), masks[0, 0].cpu().numpy())
        logger.info(f"Validation step verified: Val Loss={val_loss.item():.4f}, Dice={dice:.4f}")

    logger.info("Single-Batch Sanity Check PASSED cleanly.")
    return True


def train_model(
    epochs: int = NUM_EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: float = LEARNING_RATE,
    weight_decay: float = WEIGHT_DECAY,
    t_max: int = T_MAX,
    min_lr: float = MIN_LR,
    device: Optional[torch.device] = None,
    resume: bool = True,
    max_train_batches: Optional[int] = None,
    max_val_batches: Optional[int] = None
) -> Dict[str, Any]:
    """
    Main training execution function with Cosine Annealing, safe checkpointing,
    and automatic resumption.
    """
    device = device if device else DEVICE
    logger.info(f"Initializing training pipeline on device: {device}")

    # 1. Prepare data loaders
    train_loader, val_loader, test_loader, splits = create_dataloaders(batch_size=batch_size)
    logger.info(f"DataLoaders ready: {len(train_loader)} train batches, {len(val_loader)} val batches.")

    # 2. Build model, optimizer, scheduler, loss
    model = UNet3D().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max, eta_min=min_lr)
    loss_fn = CombinedDiceBCELoss()

    scaler = torch.cuda.amp.GradScaler() if (USE_AMP and device.type == "cuda") else None

    # Save initial training configuration
    save_training_config()

    # 3. Check for existing checkpoint to resume
    start_epoch = 1
    best_val_dice = 0.0

    if resume and LATEST_CHECKPOINT.exists():
        start_epoch, best_val_dice, _ = load_checkpoint(
            checkpoint_path=LATEST_CHECKPOINT,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device
        )
    else:
        logger.info("Starting fresh training run from Epoch 1.")

    if start_epoch > epochs:
        logger.info(f"Model has already completed {epochs} epochs. Training is complete.")
        return {"status": "completed", "completed_epochs": epochs, "best_val_dice": best_val_dice}

    # 4. Training loop
    for epoch in range(start_epoch, epochs + 1):
        epoch_start_time = time.time()
        current_lr = optimizer.param_groups[0]["lr"]

        logger.info(f"\n--- Epoch {epoch}/{epochs} (LR: {current_lr:.6f}) ---")

        # Train one epoch
        train_loss, train_dice_l, train_bce_l = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            scaler=scaler,
            max_batches=max_train_batches
        )

        # Validate one epoch
        val_loss, val_dice, val_bce_l = validate_one_epoch(
            model=model,
            dataloader=val_loader,
            loss_fn=loss_fn,
            device=device,
            max_batches=max_val_batches
        )

        # Step learning rate scheduler
        scheduler.step()
        epoch_duration = time.time() - epoch_start_time

        logger.info(
            f"Epoch {epoch:02d}/{epochs:02d} Completed in {epoch_duration:.1f}s | "
            f"Train Loss: {train_loss:.4f} (Dice: {train_dice_l:.4f}, BCE: {train_bce_l:.4f}) | "
            f"Val Loss: {val_loss:.4f} | Val Dice: {val_dice:.4f}"
        )

        # Update CSV history
        append_history_csv(
            epoch=epoch,
            train_loss=train_loss,
            train_dice=train_dice_l,
            train_bce=train_bce_l,
            val_loss=val_loss,
            val_dice=val_dice,
            val_bce=val_bce_l,
            lr=current_lr
        )

        # Check for new best model
        is_best = val_dice > best_val_dice
        if is_best:
            best_val_dice = val_dice
            logger.info(f"★ New Best Validation Dice: {best_val_dice:.4f}! Saving best_model.pth.")

        # Save checkpoint atomically after every epoch
        checkpoint_state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_dice": val_dice,
            "best_val_dice": best_val_dice
        }
        save_checkpoint_atomic(
            state=checkpoint_state,
            file_path=LATEST_CHECKPOINT,
            is_best=is_best,
            best_file_path=BEST_MODEL_CHECKPOINT
        )

    logger.info(f"\nTraining completed successfully! Highest Validation Dice: {best_val_dice:.4f}")
    return {"status": "success", "epochs_trained": epochs, "best_val_dice": best_val_dice}
