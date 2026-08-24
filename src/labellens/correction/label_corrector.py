"""
Dataset Correction and Versioning Engine (TASK 4 - Dataset Correction).
Applies human-approved label corrections to tabular dataset arrays and manages
reproducible, auditable dataset version states.
"""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from labellens import __version__


def _generate_deterministic_version_id(
    parent_version: str,
    normalized_corrections: List[Dict[str, Any]],
) -> str:
    """Generate a deterministic version identifier based on parent version and correction contents.

    Does not depend on execution timestamps to guarantee reproducibility.
    """
    if not normalized_corrections:
        return f"{parent_version}_corr_v0"

    # Sort normalized records by sample_index for determinism
    sorted_recs = sorted(
        [
            {
                "sample_index": int(r["sample_index"]),
                "new_label": int(r["new_label"]),
                "old_label": int(r["old_label"]) if r.get("old_label") is not None else None,
            }
            for r in normalized_corrections
        ],
        key=lambda x: x["sample_index"],
    )

    serialized = json.dumps(sorted_recs, sort_keys=True)
    corr_hash = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:8]
    return f"{parent_version}_corr_{corr_hash}"


def apply_label_corrections(
    X: np.ndarray,
    y: np.ndarray,
    corrections: Union[Sequence[Dict[str, Any]], Dict[int, int]],
    metadata: Optional[Dict[str, Any]] = None,
    *,
    dataset_name: str = "tabular_dataset",
    parent_version: str = "D_0",
    target_version: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Apply explicit human-approved label corrections to create a new dataset version.

    Original X and y arrays are never mutated.

    Args:
        X: Feature matrix of shape (N, D).
        y: Current observed label vector of shape (N,).
        corrections: Sequence of correction dicts (e.g. [{"sample_index": 42, "new_label": 1}, ...])
                     or dictionary mapping {sample_index: new_label}.
        metadata: Optional dictionary of dataset/profiling metadata.
        dataset_name: Identifier for dataset.
        parent_version: Identifier of the source dataset version (default "D_0").
        target_version: Optional explicit target version identifier. If None, auto-generated deterministically.

    Returns:
        X_corr: Copy of feature matrix (shape (N, D)).
        y_corr: Corrected label vector of shape (N,).
        version_metadata: JSON-serializable version metadata and audit log.

    Raises:
        TypeError: If X, y, or corrections have invalid types.
        ValueError: If inputs, indices, labels, or correction records are invalid or conflicting.
    """
    # ---------------------------------------------------------
    # 1. Input Validation: Arrays
    # ---------------------------------------------------------
    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a numpy.ndarray.")

    if not isinstance(y, np.ndarray):
        raise TypeError("y must be a numpy.ndarray.")

    if X.ndim != 2:
        raise ValueError(f"X must be a 2D array, got shape {X.shape}.")

    if y.ndim != 1:
        raise ValueError(f"y must be a 1D array, got shape {y.shape}.")

    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite real values.")

    if not np.issubdtype(y.dtype, np.integer):
        raise TypeError("y must be a one-dimensional integer NumPy array.")

    if not np.all(np.isfinite(y)):
        raise ValueError("y must contain only finite integer values.")

    N, D = X.shape
    if len(y) != N:
        raise ValueError(f"Length mismatch: X has {N} samples, y has {len(y)} samples.")

    if N == 0:
        raise ValueError("Dataset is empty (N=0).")

    allowed_labels = set(np.unique(y).tolist())

    # ---------------------------------------------------------
    # 2. Normalize and Validate Correction Records
    # ---------------------------------------------------------
    raw_records: List[Dict[str, Any]] = []

    if isinstance(corrections, dict):
        for idx, n_lbl in corrections.items():
            raw_records.append({"sample_index": idx, "new_label": n_lbl})
    elif isinstance(corrections, Sequence) and not isinstance(corrections, (str, bytes)):
        for item in corrections:
            if not isinstance(item, dict):
                raise TypeError(
                    f"Each correction item must be a dictionary, got {type(item).__name__}."
                )
            raw_records.append(item)
    else:
        raise TypeError(
            "corrections must be a sequence of dicts or a Dict[int, int]."
        )

    # Validate individual records and detect duplicates/conflicts
    normalized_map: Dict[int, Dict[str, Any]] = {}
    normalized_list: List[Dict[str, Any]] = []

    for item in raw_records:
        if "sample_index" not in item or "new_label" not in item:
            raise ValueError(
                f"Correction record missing required keys ('sample_index', 'new_label'): {item}"
            )

        idx = item["sample_index"]
        if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)):
            raise TypeError(f"sample_index must be an integer, got {type(idx).__name__} ({idx}).")
        idx = int(idx)

        if idx < 0 or idx >= N:
            raise ValueError(
                f"sample_index {idx} is out of bounds for dataset of length {N}."
            )

        new_lbl = item["new_label"]
        if isinstance(new_lbl, bool) or not isinstance(new_lbl, (int, np.integer)):
            raise TypeError(f"new_label must be an integer, got {type(new_lbl).__name__} ({new_lbl}).")
        new_lbl = int(new_lbl)

        if new_lbl not in allowed_labels and not (0 <= new_lbl < len(allowed_labels)):
            raise ValueError(
                f"new_label {new_lbl} is invalid for dataset with allowed labels {sorted(list(allowed_labels))}."
            )

        old_lbl_given = item.get("old_label")
        if old_lbl_given is not None:
            if isinstance(old_lbl_given, bool) or not isinstance(old_lbl_given, (int, np.integer)):
                raise TypeError(f"old_label must be an integer, got {type(old_lbl_given).__name__}.")
            old_lbl_given = int(old_lbl_given)
            current_obs_lbl = int(y[idx])
            if old_lbl_given != current_obs_lbl:
                raise ValueError(
                    f"old_label mismatch for sample_index {idx}: provided old_label={old_lbl_given}, "
                    f"but current observed label is {current_obs_lbl}."
                )

        # Duplicate & Conflict Checking Policy:
        # - Identical duplicate (same index, same new_label): deduplicate safely.
        # - Conflicting duplicate (same index, DIFFERENT new_label): raise ValueError.
        if idx in normalized_map:
            prev_record = normalized_map[idx]
            if prev_record["new_label"] != new_lbl:
                raise ValueError(
                    f"Conflicting corrections detected for sample_index {idx}: "
                    f"previously requested new_label={prev_record['new_label']}, "
                    f"now requested new_label={new_lbl}."
                )
            # Identical duplicate -> skip adding second record
            continue

        record_entry = {
            "sample_index": idx,
            "old_label": int(y[idx]),
            "new_label": new_lbl,
            "is_changed": bool(y[idx] != new_lbl),
            "reviewer_id": str(item.get("reviewer_id", "human_reviewer")),
            "reason": str(item.get("reason", "")),
        }
        if "priority_score" in item and item["priority_score"] is not None:
            record_entry["priority_score"] = float(item["priority_score"])

        normalized_map[idx] = record_entry
        normalized_list.append(record_entry)

    # ---------------------------------------------------------
    # 3. Create Copies and Apply Label Changes
    # ---------------------------------------------------------
    X_corr = X.copy()
    y_corr = y.copy()

    corrected_indices: List[int] = []
    num_actual_changes = 0

    for rec in normalized_list:
        idx = rec["sample_index"]
        new_lbl = rec["new_label"]
        if rec["is_changed"]:
            y_corr[idx] = new_lbl
            corrected_indices.append(idx)
            num_actual_changes += 1

    # ---------------------------------------------------------
    # 4. Version Identifier & Metadata Construction
    # ---------------------------------------------------------
    eff_dataset_name = dataset_name
    if metadata is not None and isinstance(metadata, dict):
        eff_dataset_name = metadata.get("dataset_name", dataset_name)

    if target_version is not None:
        version_id = str(target_version)
    else:
        version_id = _generate_deterministic_version_id(parent_version, normalized_list)

    from datetime import datetime, timezone
    created_at_iso = datetime.now(timezone.utc).isoformat()

    version_metadata = {
        "dataset_name": str(eff_dataset_name),
        "parent_version": str(parent_version),
        "version_id": str(version_id),
        "sample_count": int(N),
        "feature_count": int(D),
        "class_count": int(len(allowed_labels)),
        "num_corrections_submitted": int(len(raw_records)),
        "num_corrections_applied": int(num_actual_changes),
        "corrected_indices": sorted(corrected_indices),
        "correction_history": normalized_list,
        "artifact_version": f"labellens-v{__version__}",
        "created_at": created_at_iso,
    }

    return X_corr, y_corr, version_metadata


def save_corrected_dataset(
    X_corr: np.ndarray,
    y_corr: np.ndarray,
    manifest: Dict[str, Any],
    output_dir: Union[str, Path],
    *,
    overwrite: bool = False,
) -> Path:
    """Save corrected dataset arrays, version manifest, and audit logs to disk.

    Directory structure:
        output_dir/
            X.npy
            y.npy
            manifest.json
            corrections.json

    Args:
        X_corr: Corrected feature matrix array of shape (N, D).
        y_corr: Corrected label vector array of shape (N,).
        manifest: JSON-serializable version metadata dictionary.
        output_dir: Target output directory path.
        overwrite: If False, raises FileExistsError if output directory exists and is non-empty.

    Returns:
        Path to the output directory containing saved artifacts.

    Raises:
        FileExistsError: If output directory exists and is non-empty when overwrite=False.
    """
    path = Path(output_dir)
    if path.exists() and any(path.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"Target directory '{path}' already exists and contains files. "
                "Set overwrite=True to permit overwriting."
            )

    path.mkdir(parents=True, exist_ok=True)
    np.save(path / "X.npy", X_corr)
    np.save(path / "y.npy", y_corr)

    # Save manifest.json
    with open(path / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # Save corrections.json
    corrections_history = manifest.get("correction_history", [])
    with open(path / "corrections.json", "w", encoding="utf-8") as f:
        json.dump(corrections_history, f, indent=2)

    return path
