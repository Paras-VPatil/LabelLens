"""
Review Cost Estimation Module (TASK 3.2).
Estimates human reviewer investigation difficulty for observed labels using
feature-space boundary ambiguity and class complexity metrics.
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
from labellens import __version__


def compute_review_cost(
    X: np.ndarray,
    y: np.ndarray,
    metadata: Optional[Dict[str, Any]] = None,
    *,
    ambiguity_weight: float = 0.7,
    class_complexity_weight: float = 0.3,
    epsilon: float = 1e-6,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute positive review cost vector and metadata for tabular dataset.

    Args:
        X: Preprocessed 2D feature matrix of shape (N, D).
        y: Observed 1D integer labels of shape (N,).
        metadata: Optional dictionary of ingestion profiling metadata.
        ambiguity_weight: Weight for sample boundary ambiguity contribution.
        class_complexity_weight: Weight for class complexity contribution.
        epsilon: Small positive float to prevent division by zero and enforce > 0 output.

    Returns:
        review_cost: Strictly positive float64 vector of shape (N,).
        metadata: JSON-serializable dictionary containing dataset and cost statistics.

    Raises:
        TypeError: If X or y are not NumPy arrays.
        ValueError: If input matrices/arrays or parameters violate specifications.
    """
    # ---------------------------------------------------------
    # Input Validation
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
        raise ValueError("X must contain only finite real values (no NaN or Inf).")

    if not np.issubdtype(y.dtype, np.integer):
        raise TypeError("y must be a one-dimensional integer NumPy array.")

    if not np.all(np.isfinite(y)):
        raise ValueError("y must contain only finite integer values.")

    if len(X) != len(y):
        raise ValueError(
            f"Length mismatch: X has {len(X)} samples, y has {len(y)} samples."
        )

    if len(X) == 0:
        raise ValueError("Dataset is empty (N=0).")

    unique_classes = np.unique(y)
    n_classes = len(unique_classes)

    if n_classes < 2:
        raise ValueError(
            f"Dataset must have at least two classes, found {n_classes} class(es)."
        )

    if not np.array_equal(unique_classes, np.arange(n_classes)):
        raise ValueError(
            f"Labels must be contiguous integers 0..C-1, found {unique_classes.tolist()}."
        )

    if (
        not isinstance(ambiguity_weight, (int, float))
        or not np.isfinite(ambiguity_weight)
        or ambiguity_weight < 0
    ):
        raise ValueError(
            f"ambiguity_weight must be a non-negative finite float, got {ambiguity_weight}."
        )

    if (
        not isinstance(class_complexity_weight, (int, float))
        or not np.isfinite(class_complexity_weight)
        or class_complexity_weight < 0
    ):
        raise ValueError(
            f"class_complexity_weight must be a non-negative finite float, got {class_complexity_weight}."
        )

    weight_sum = ambiguity_weight + class_complexity_weight
    if weight_sum <= 0:
        raise ValueError(
            "ambiguity_weight and class_complexity_weight cannot both sum to zero."
        )

    if (
        not isinstance(epsilon, (int, float))
        or not np.isfinite(epsilon)
        or epsilon <= 0
    ):
        raise ValueError(f"epsilon must be a positive finite float, got {epsilon}.")

    N, D = X.shape
    C = n_classes

    # ---------------------------------------------------------
    # STEP 1: CLASS CENTROIDS
    # ---------------------------------------------------------
    centroids = np.zeros((C, D), dtype=np.float64)
    for c in range(C):
        centroids[c] = np.mean(X[y == c], axis=0)

    # ---------------------------------------------------------
    # STEP 2: SAMPLE BOUNDARY AMBIGUITY
    # ---------------------------------------------------------
    # Euclidean distance matrix dists of shape (N, C)
    dists = np.linalg.norm(X[:, np.newaxis, :] - centroids[np.newaxis, :, :], axis=2)

    d_own = dists[np.arange(N), y]

    dists_other = dists.copy()
    dists_other[np.arange(N), y] = np.inf
    d_other = np.min(dists_other, axis=1)

    relative_margin = (d_other - d_own) / (d_other + d_own + epsilon)
    ambiguity = (1.0 - np.clip(relative_margin, -1.0, 1.0)) / 2.0

    # ---------------------------------------------------------
    # STEP 3: CLASS COMPLEXITY
    # ---------------------------------------------------------
    centroid_dists = np.linalg.norm(
        centroids[:, np.newaxis, :] - centroids[np.newaxis, :, :], axis=2
    )

    nearest_centroid_dists = np.zeros(C, dtype=np.float64)
    for c in range(C):
        other_dists = centroid_dists[c].copy()
        other_dists[c] = np.inf
        nearest_centroid_dists[c] = np.min(other_dists)

    inv_nearest_dists = 1.0 / (nearest_centroid_dists + epsilon)
    inv_min = np.min(inv_nearest_dists)
    inv_max = np.max(inv_nearest_dists)
    inv_range = inv_max - inv_min

    if np.isclose(inv_range, 0.0) or inv_range == 0.0:
        class_complexity = np.zeros(C, dtype=np.float64)
    else:
        class_complexity = (inv_nearest_dists - inv_min) / inv_range

    sample_complexity = class_complexity[y]

    # ---------------------------------------------------------
    # STEP 4: FINAL REVIEW COST
    # ---------------------------------------------------------
    normalized_ambiguity_weight = ambiguity_weight / weight_sum
    normalized_complexity_weight = class_complexity_weight / weight_sum

    raw_cost = (
        normalized_ambiguity_weight * ambiguity
        + normalized_complexity_weight * sample_complexity
    )

    review_cost = epsilon + (1.0 - epsilon) * np.clip(raw_cost, 0.0, 1.0)
    review_cost = review_cost.astype(np.float64)

    # ---------------------------------------------------------
    # METADATA
    # ---------------------------------------------------------
    dataset_name = "tabular_dataset"
    if metadata is not None and isinstance(metadata, dict):
        dataset_name = metadata.get("dataset_name", dataset_name)

    res_metadata = {
        "dataset_name": str(dataset_name),
        "sample_count": int(N),
        "feature_count": int(D),
        "class_count": int(C),
        "ambiguity_weight": float(ambiguity_weight),
        "class_complexity_weight": float(class_complexity_weight),
        "normalized_ambiguity_weight": float(normalized_ambiguity_weight),
        "normalized_class_complexity_weight": float(normalized_complexity_weight),
        "epsilon": float(epsilon),
        "centroid_distance_summary_statistics": {
            "min_nearest_centroid_distance": float(np.min(nearest_centroid_dists)),
            "max_nearest_centroid_distance": float(np.max(nearest_centroid_dists)),
            "mean_nearest_centroid_distance": float(np.mean(nearest_centroid_dists)),
            "std_nearest_centroid_distance": float(np.std(nearest_centroid_dists)),
        },
        "review_cost_min": float(np.min(review_cost)),
        "review_cost_max": float(np.max(review_cost)),
        "review_cost_mean": float(np.mean(review_cost)),
        "review_cost_std": float(np.std(review_cost)),
        "artifact_version": f"labellens-v{__version__}",
    }

    return review_cost, res_metadata


def save_review_cost_artifacts(
    review_cost: np.ndarray,
    manifest: Dict[str, Any],
    output_dir: Union[str, Path],
    *,
    overwrite: bool = False,
) -> Path:
    """Save review cost output vector and manifest to disk.

    Directory structure:
        output_dir/
            review_cost.npy
            manifest.json

    Args:
        review_cost: Cost vector array of shape (N,).
        manifest: JSON-serializable dictionary.
        output_dir: Target directory path.
        overwrite: If False, raises FileExistsError if output directory exists and is non-empty.

    Returns:
        Path to the directory containing saved artifacts.
    """
    path = Path(output_dir)
    if path.exists() and any(path.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"Target directory '{path}' already exists and contains files. "
                "Set overwrite=True to permit overwriting."
            )

    path.mkdir(parents=True, exist_ok=True)
    np.save(path / "review_cost.npy", review_cost)

    with open(path / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return path
