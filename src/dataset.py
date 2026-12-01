"""
Dataset splitting, PyTorch Dataset, and DataLoader creation for BraTS 2021.
Ensures strict patient-level separation with persistent JSON serialization.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from config import (
    SPLITS_FILE,
    SPLIT_RATIOS,
    RANDOM_SEED,
    BATCH_SIZE,
    NUM_WORKERS,
    PATCH_SIZE
)
from src.data_loader import discover_patients, load_patient_raw_data
from src.preprocessing import preprocess_patient
from src.patch_extraction import extract_tumor_centered_patch


def get_or_create_patient_splits(
    patient_records: Optional[List[Dict[str, Any]]] = None,
    splits_file: Optional[Path] = None,
    ratios: Optional[Dict[str, float]] = None,
    seed: int = RANDOM_SEED
) -> Dict[str, List[str]]:
    """
    Load existing patient splits if available, or generate a reproducible patient-level split.
    Guarantees strict disjointness (no patient overlap between splits).

    Args:
        patient_records: List of discovered patient dictionaries.
        splits_file: Path to patient_splits.json.
        ratios: Dictionary of {'train': 0.70, 'val': 0.15, 'test': 0.15}.
        seed: Random seed for deterministic shuffling.

    Returns:
        Dictionary with keys 'train', 'val', 'test' containing patient ID lists.
    """
    splits_file = Path(splits_file) if splits_file else SPLITS_FILE
    ratios = ratios if ratios else SPLIT_RATIOS

    # 1. Load existing splits if file exists to prevent leakage or split divergence
    if splits_file.exists():
        with open(splits_file, "r", encoding="utf-8") as f:
            splits = json.load(f)
        print(f"[Dataset Split] Loaded existing splits from {splits_file}: "
              f"{len(splits['train'])} train, {len(splits['val'])} val, {len(splits['test'])} test.")
        return splits

    # 2. Generate new split
    if patient_records is None:
        patient_records = discover_patients()

    patient_ids = [p["patient_id"] for p in patient_records]
    total_patients = len(patient_ids)

    rng = np.random.RandomState(seed)
    shuffled_ids = rng.permutation(patient_ids).tolist()

    n_train = int(total_patients * ratios["train"])
    n_val = int(total_patients * ratios["val"])
    # Allocate remaining patients to test to ensure total matches exactly
    n_test = total_patients - n_train - n_val

    train_ids = shuffled_ids[:n_train]
    val_ids = shuffled_ids[n_train:n_train + n_val]
    test_ids = shuffled_ids[n_train + n_val:]

    # Strict disjointness verification
    train_set, val_set, test_set = set(train_ids), set(val_ids), set(test_ids)
    assert len(train_set & val_set) == 0, "[Split Error] Overlap between train and val sets!"
    assert len(train_set & test_set) == 0, "[Split Error] Overlap between train and test sets!"
    assert len(val_set & test_set) == 0, "[Split Error] Overlap between val and test sets!"
    assert len(train_set) + len(val_set) + len(test_set) == total_patients, "[Split Error] Patient count mismatch!"

    splits = {
        "metadata": {
            "total_patients": total_patients,
            "train_ratio": ratios["train"],
            "val_ratio": ratios["val"],
            "test_ratio": ratios["test"],
            "random_seed": seed
        },
        "train": train_ids,
        "val": val_ids,
        "test": test_ids
    }

    splits_file.parent.mkdir(parents=True, exist_ok=True)
    with open(splits_file, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=4)

    print(f"[Dataset Split] Generated and saved reproducible split to {splits_file}: "
          f"{len(train_ids)} train, {len(val_ids)} val, {len(test_ids)} test (Total: {total_patients}).")
    return splits


class BraTSDataset(Dataset):
    """
    PyTorch Dataset for BraTS 2021 multimodal brain tumor segmentation.
    Loads patient NIfTI volumes, applies Z-score normalisation, and extracts 3D patches.
    """

    def __init__(
        self,
        patient_records: List[Dict[str, Any]],
        is_train: bool = True,
        patch_size: Tuple[int, int, int] = PATCH_SIZE,
        jitter: int = 8
    ):
        """
        Args:
            patient_records: List of patient records (containing paths to modalities and seg).
            is_train: True for training set (enables coordinate jitter), False otherwise.
            patch_size: 3D patch dimensions (default: 128, 128, 128).
            jitter: Coordinate jitter range in voxels for training patch augmentation.
        """
        self.patient_records = patient_records
        self.is_train = is_train
        self.patch_size = patch_size
        self.jitter = jitter if is_train else 0

    def __len__(self) -> int:
        return len(self.patient_records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        """
        Returns:
            mri_patch: Tensor of shape (4, 128, 128, 128) - float32.
            mask_patch: Tensor of shape (1, 128, 128, 128) - float32 (includes channel dim).
            patient_id: String patient identifier.
        """
        record = self.patient_records[idx]
        patient_id = record["patient_id"]

        # 1. Load raw modalities and segmentation mask
        modalities_dict, seg_volume, _ = load_patient_raw_data(record)

        # 2. Preprocess: non-zero z-score and 4-modality stacking, binary mask conversion
        stacked_mri, binary_mask = preprocess_patient(modalities_dict, seg_volume)

        # 3. Extract 3D patch
        mri_patch, mask_patch = extract_tumor_centered_patch(
            mri_volume=stacked_mri,
            mask_volume=binary_mask,
            patch_size=self.patch_size,
            jitter=self.jitter
        )

        # 4. Convert to PyTorch tensors with explicit channel dimension for mask
        # MRI patch shape: (4, 128, 128, 128)
        # Mask patch shape: (1, 128, 128, 128)
        mri_tensor = torch.from_numpy(mri_patch).float()
        mask_tensor = torch.from_numpy(mask_patch).float().unsqueeze(0)

        return mri_tensor, mask_tensor, patient_id


def create_dataloaders(
    patient_records: Optional[List[Dict[str, Any]]] = None,
    splits_file: Optional[Path] = None,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    patch_size: Tuple[int, int, int] = PATCH_SIZE
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, List[str]]]:
    """
    Create PyTorch DataLoaders for train, validation, and test sets.

    Returns:
        Tuple of (train_loader, val_loader, test_loader, splits_dict).
    """
    if patient_records is None:
        patient_records = discover_patients()

    # Index records by patient_id
    records_by_id = {p["patient_id"]: p for p in patient_records}

    splits = get_or_create_patient_splits(
        patient_records=patient_records,
        splits_file=splits_file
    )

    train_records = [records_by_id[pid] for pid in splits["train"] if pid in records_by_id]
    val_records = [records_by_id[pid] for pid in splits["val"] if pid in records_by_id]
    test_records = [records_by_id[pid] for pid in splits["test"] if pid in records_by_id]

    train_dataset = BraTSDataset(train_records, is_train=True, patch_size=patch_size)
    val_dataset = BraTSDataset(val_records, is_train=False, patch_size=patch_size)
    test_dataset = BraTSDataset(test_records, is_train=False, patch_size=patch_size)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader, test_loader, splits
