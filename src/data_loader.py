"""
Data discovery and NIfTI file loading module for BraTS 2021.
Handles scanning patient folders, validating modality files, and loading 3D volumes.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import nibabel as nib

from config import DATASET_DIR, MODALITIES


def discover_patients(dataset_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """
    Scan dataset directory for patient folders and ensure all 4 modalities + seg exist.

    Args:
        dataset_dir: Path to BraTS2021 dataset root directory.

    Returns:
        List of patient dictionaries with 'patient_id', 'folder_path', and paths for each modality.
    """
    dataset_dir = Path(dataset_dir) if dataset_dir else DATASET_DIR
    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"[DataLoader Error] Dataset directory not found at: {dataset_dir}. "
            "Please configure BRATS_DATA_DIR or verify folder path."
        )

    patient_records = []
    # Identify directories starting with BraTS2021_ or containing patient scans
    candidate_folders = [
        d for d in dataset_dir.iterdir()
        if d.is_dir() and not d.name.startswith(".") and not d.name == "__pycache__"
    ]
    candidate_folders.sort(key=lambda p: p.name)

    for p_dir in candidate_folders:
        p_id = p_dir.name
        files = {
            "patient_id": p_id,
            "folder": str(p_dir)
        }

        # Look for modality files: {p_id}_{mod}.nii.gz or *_{mod}.nii.gz
        is_complete = True
        for mod in MODALITIES:
            mod_matches = list(p_dir.glob(f"*{mod}.nii*"))
            # Exclude t1 when searching for t1ce or vice versa if not exact suffix
            mod_matches = [m for m in mod_matches if f"_{mod}.nii" in m.name]
            if mod_matches:
                files[mod] = str(mod_matches[0])
            else:
                is_complete = False
                break

        # Check segmentation mask
        seg_matches = list(p_dir.glob("*_seg.nii*"))
        if seg_matches:
            files["seg"] = str(seg_matches[0])
        else:
            is_complete = False

        if is_complete:
            patient_records.append(files)

    return patient_records


def load_nifti_file(file_path: str) -> Tuple[np.ndarray, np.ndarray, Any]:
    """
    Safely load a NIfTI (.nii or .nii.gz) file using NiBabel.

    Args:
        file_path: Absolute or relative path to NIfTI file.

    Returns:
        Tuple of (numpy array as float32, affine 4x4 matrix, nibabel header).
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"[NIfTI Loader Error] File not found: {file_path}")

    try:
        nimg = nib.load(str(path))
        data = np.asarray(nimg.dataobj, dtype=np.float32)
        affine = nimg.affine
        header = nimg.header
        return data, affine, header
    except Exception as e:
        raise IOError(f"[NIfTI Loader Error] Failed to read {file_path}. Error: {e}")


def load_patient_raw_data(patient_record: Dict[str, str]) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """
    Load raw 3D volumes for all 4 MRI modalities and the segmentation mask for a patient.
    Validates that spatial dimensions match across all volumes.

    Args:
        patient_record: Dictionary containing file paths for 't1', 't1ce', 't2', 'flair', 'seg'.

    Returns:
        Tuple of:
            - modalities_dict: {"t1": np.ndarray, "t1ce": np.ndarray, "t2": np.ndarray, "flair": np.ndarray}
            - seg_data: np.ndarray (original integer segmentation labels)
            - affine: np.ndarray (4x4 affine matrix from reference modality)
    """
    modalities_dict = {}
    reference_shape = None
    reference_affine = None

    for mod in MODALITIES:
        data, affine, _ = load_nifti_file(patient_record[mod])
        if reference_shape is None:
            reference_shape = data.shape
            reference_affine = affine
        elif data.shape != reference_shape:
            raise ValueError(
                f"[Dimension Mismatch] Patient {patient_record.get('patient_id')}: "
                f"Modality '{mod}' shape {data.shape} does not match reference shape {reference_shape}"
            )
        modalities_dict[mod] = data

    seg_data, _, _ = load_nifti_file(patient_record["seg"])
    if seg_data.shape != reference_shape:
        raise ValueError(
            f"[Dimension Mismatch] Patient {patient_record.get('patient_id')}: "
            f"Segmentation mask shape {seg_data.shape} does not match modalities shape {reference_shape}"
        )

    return modalities_dict, seg_data, reference_affine
