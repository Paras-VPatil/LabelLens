"""
Signal B: k-NN Feature-Space Neighborhood Disagreement (TASK-005).
Identifies samples whose assigned label disagrees with the labels of their nearest neighbors in feature space.
"""

import json
from pathlib import Path
from typing import Dict, Any, Tuple, Union, Optional
import numpy as np
from sklearn.neighbors import NearestNeighbors

from labellens import __version__
from labellens.signals.base import BaseSignal


def compute_neighborhood_disagreement(
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_neighbors: int = 10,
    metric: str = "euclidean",
    metadata: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute S_B neighborhood label disagreement scores for each sample.

    Args:
        X: Preprocessed feature matrix of shape (N, D).
        y: Observed class labels of shape (N,).
        n_neighbors: Requested number of nearest neighbors (default 10).
        metric: Distance metric for k-NN (default 'euclidean').
        metadata: Optional dataset metadata dictionary.

    Returns:
        Tuple of (signal_b: np.ndarray of shape (N,) float64 in [0, 1], signal_metadata: dict).
    """
    # 1. Input validations
    if not isinstance(X, np.ndarray) or X.ndim != 2:
        raise ValueError(f"X must be a 2D numpy array, got {type(X)}.")

    if not isinstance(y, np.ndarray) or y.ndim != 1:
        raise ValueError(f"y must be a 1D numpy array, got {type(y)}.")

    if len(X) != len(y):
        raise ValueError(f"Length mismatch: len(X)={len(X)} != len(y)={len(y)}.")

    N = len(y)
    if N < 3:
        raise ValueError(f"Dataset must contain at least 3 samples, got N={N}.")

    if np.isnan(X).any() or np.isinf(X).any():
        raise ValueError("X contains NaN or infinite values.")

    if not np.issubdtype(y.dtype, np.integer):
        raise ValueError(f"y must have an integer dtype, got {y.dtype}.")

    classes = np.unique(y)
    C = len(classes)
    if not np.array_equal(classes, np.arange(C)):
        raise ValueError("Labels must be contiguous integers from 0 to C-1.")

    if not isinstance(n_neighbors, (int, np.integer)) or n_neighbors < 1:
        raise ValueError(f"n_neighbors must be an integer >= 1, got {n_neighbors}.")

    # 2. Immutability & effective k
    effective_k = min(int(n_neighbors), N - 1)
    X_arr = X.copy()
    y_arr = y.copy()

    # 3. Fit NearestNeighbors & Query
    nn = NearestNeighbors(n_neighbors=effective_k + 1, metric=metric, n_jobs=1)
    nn.fit(X_arr)
    indices = nn.kneighbors(X_arr, return_distance=False)

    # 4. Exclude self index
    neighbor_indices = np.zeros((N, effective_k), dtype=int)
    for i in range(N):
        row_neighbors = indices[i]
        filtered = [idx for idx in row_neighbors if idx != i]
        if len(filtered) > effective_k:
            filtered = filtered[:effective_k]
        neighbor_indices[i] = filtered

    # 5. Compute disagreement score
    neighbor_labels = y_arr[neighbor_indices]
    mismatches = (neighbor_labels != y_arr[:, np.newaxis]).mean(axis=1)

    signal_b = np.clip(mismatches.astype(np.float64), 0.0, 1.0)

    # 6. Metadata construction
    meta_in = metadata if isinstance(metadata, dict) else {}
    ds_name = str(meta_in.get("dataset_name", "dataset"))

    signal_metadata = {
        "dataset_name": ds_name,
        "sample_count": int(N),
        "feature_count": int(X.shape[1]),
        "class_count": int(C),
        "requested_k": int(n_neighbors),
        "effective_k": int(effective_k),
        "distance_metric": str(metric),
        "score_min": float(np.min(signal_b)),
        "score_max": float(np.max(signal_b)),
        "score_mean": float(np.mean(signal_b)),
        "score_std": float(np.std(signal_b)),
        "artifact_version": f"labellens-v{__version__}",
    }

    return signal_b, signal_metadata


def save_signal_b_artifacts(
    signal_b: np.ndarray,
    manifest: Dict[str, Any],
    output_dir: Union[str, Path],
    *,
    overwrite: bool = False,
) -> Path:
    """Save Signal B output vector and manifest to disk.

    Directory structure:
        output_dir/
            signal_b.npy
            manifest.json
    """
    path = Path(output_dir)
    if path.exists() and any(path.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"Target directory '{path}' already exists and contains files. "
                "Set overwrite=True to permit overwriting."
            )

    path.mkdir(parents=True, exist_ok=True)
    np.save(path / "signal_b.npy", signal_b)

    with open(path / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return path


class NeighborhoodDisagreementSignal(BaseSignal):
    """Measures geometric contradiction between an instance label and its topological neighbors."""

    def __init__(self, n_neighbors: int = 10, metric: str = "euclidean"):
        self.n_neighbors = n_neighbors
        self.metric = metric

    @property
    def name(self) -> str:
        return "signal_b_neighborhood"

    def compute(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute neighborhood mismatch score vector S_B in [0, 1]^N."""
        signal_b, _ = compute_neighborhood_disagreement(
            X, y, n_neighbors=self.n_neighbors, metric=self.metric
        )
        return signal_b
