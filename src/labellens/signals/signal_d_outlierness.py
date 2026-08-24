"""
Signal D: Outlierness in Feature Space (TASK-006).
Implements Isolation Forest and Local Outlier Factor (LOF) to compute feature-space sample anomaly score.
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

from labellens import __version__
from labellens.signals.base import BaseSignal
from labellens.signals.signal_utils import normalize_01, validate_signal_vector


def compute_outlierness_signal(
    X: np.ndarray,
    *,
    seed: int = 42,
    n_estimators: int = 200,
    n_neighbors: int = 20,
    isolation_forest_weight: float = 0.5,
    lof_weight: float = 0.5,
    metadata: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute feature-space outlierness score vector S_D in [0, 1]^N.

    Args:
        X: Feature matrix of shape (N, D), float64, preprocessed/standardized.
        seed: Random seed for Isolation Forest (integer).
        n_estimators: Number of trees for Isolation Forest (positive integer).
        n_neighbors: Number of neighbors for LOF (integer >= 2).
        isolation_forest_weight: Weight for Isolation Forest component (finite float >= 0.0).
        lof_weight: Weight for LOF component (finite float >= 0.0).
        metadata: Optional metadata dict.

    Returns:
        Tuple of (S_D: np.ndarray shape (N,) float64 in [0, 1], signal_metadata: dict).
    """
    # 1. Input validations
    if not isinstance(X, np.ndarray) or X.ndim != 2:
        raise ValueError(f"X must be a 2D numpy array, got {type(X)}.")

    N, D = X.shape
    if N < 3:
        raise ValueError(f"Dataset must contain at least 3 samples, got N={N}.")

    if D < 1:
        raise ValueError(f"Dataset must contain at least 1 feature, got D={D}.")

    if np.isnan(X).any() or np.isinf(X).any():
        raise ValueError("X contains NaN or infinite values.")

    # Validate seed (integer, non-bool, finite)
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an integer, got {type(seed).__name__}.")

    # Validate n_estimators (positive integer, non-bool)
    if isinstance(n_estimators, bool) or not isinstance(n_estimators, (int, np.integer)):
        raise TypeError(f"n_estimators must be an integer, got {type(n_estimators).__name__}.")
    if n_estimators <= 0:
        raise ValueError(f"n_estimators must be a positive integer, got {n_estimators}.")

    # Validate n_neighbors (integer >= 2, non-bool)
    if isinstance(n_neighbors, bool) or not isinstance(n_neighbors, (int, np.integer)):
        raise TypeError(f"n_neighbors must be an integer, got {type(n_neighbors).__name__}.")
    if n_neighbors < 2:
        raise ValueError(f"n_neighbors must be an integer >= 2, got {n_neighbors}.")

    # Validate isolation_forest_weight (finite numeric >= 0, non-bool)
    if isinstance(isolation_forest_weight, bool) or not isinstance(isolation_forest_weight, (int, float, np.number)):
        raise TypeError(f"isolation_forest_weight must be a finite number, got {type(isolation_forest_weight).__name__}.")
    if not np.isfinite(isolation_forest_weight):
        raise ValueError(f"isolation_forest_weight must be finite, got {isolation_forest_weight}.")
    if isolation_forest_weight < 0:
        raise ValueError(f"isolation_forest_weight must be non-negative, got {isolation_forest_weight}.")

    # Validate lof_weight (finite numeric >= 0, non-bool)
    if isinstance(lof_weight, bool) or not isinstance(lof_weight, (int, float, np.number)):
        raise TypeError(f"lof_weight must be a finite number, got {type(lof_weight).__name__}.")
    if not np.isfinite(lof_weight):
        raise ValueError(f"lof_weight must be finite, got {lof_weight}.")
    if lof_weight < 0:
        raise ValueError(f"lof_weight must be non-negative, got {lof_weight}.")

    total_weight = isolation_forest_weight + lof_weight
    if total_weight <= 0:
        raise ValueError("Sum of isolation_forest_weight and lof_weight must be greater than zero.")

    # 2. Immutability and effective neighbor capping
    effective_n_neighbors = min(int(n_neighbors), N - 1)
    X_arr = X.copy()

    # 3. Isolation Forest scoring
    iso = IsolationForest(
        n_estimators=int(n_estimators),
        random_state=int(seed),
    )
    iso.fit(X_arr)
    if_raw = -iso.score_samples(X_arr)

    # 4. LOF scoring
    lof = LocalOutlierFactor(
        n_neighbors=effective_n_neighbors,
        novelty=False,
    )
    lof.fit_predict(X_arr)
    lof_raw = -lof.negative_outlier_factor_

    # 5. Component min-max normalization
    if_norm = normalize_01(if_raw)
    lof_norm = normalize_01(lof_raw)

    # 6. Weight normalization and fusion
    w_if = float(isolation_forest_weight / total_weight)
    w_lof = float(lof_weight / total_weight)

    fused_score = w_if * if_norm + w_lof * lof_norm
    S_D = np.clip(fused_score.astype(np.float64), 0.0, 1.0)

    validate_signal_vector(S_D, N, "signal_d")

    # 7. Metadata construction
    meta_in = metadata if isinstance(metadata, dict) else {}
    ds_name = str(meta_in.get("dataset_name", "dataset"))

    signal_metadata = {
        "dataset_name": ds_name,
        "sample_count": int(N),
        "feature_count": int(D),
        "seed": int(seed),
        "n_estimators": int(n_estimators),
        "isolation_forest_estimators": int(n_estimators),
        "requested_lof_neighbors": int(n_neighbors),
        "effective_lof_neighbors": int(effective_n_neighbors),
        "n_neighbors": int(n_neighbors),
        "effective_n_neighbors": int(effective_n_neighbors),
        "isolation_forest_weight": float(isolation_forest_weight),
        "lof_weight": float(lof_weight),
        "normalized_isolation_forest_weight": w_if,
        "normalized_lof_weight": w_lof,
        "score_min": float(np.min(S_D)),
        "score_max": float(np.max(S_D)),
        "score_mean": float(np.mean(S_D)),
        "score_std": float(np.std(S_D)),
        "artifact_version": f"labellens-v{__version__}",
    }

    return S_D, signal_metadata


def save_signal_d_artifacts(
    signal_d: np.ndarray,
    manifest: Dict[str, Any],
    output_dir: Union[str, Path],
    *,
    overwrite: bool = False,
) -> Path:
    """Save Signal D output vector and manifest to disk.

    Directory structure:
        output_dir/
            signal_d.npy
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
    np.save(path / "signal_d.npy", signal_d)

    with open(path / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return path


class OutliernessSignal(BaseSignal):
    """Measures geometric density and feature-space anomaly score."""

    def __init__(
        self,
        seed: int = 42,
        n_estimators: int = 200,
        n_neighbors: int = 20,
        isolation_forest_weight: float = 0.5,
        lof_weight: float = 0.5,
        random_state: Optional[int] = None,
    ):
        if random_state is not None:
            seed = random_state
        self.seed = seed
        self.n_estimators = n_estimators
        self.n_neighbors = n_neighbors
        self.isolation_forest_weight = isolation_forest_weight
        self.lof_weight = lof_weight

    @property
    def name(self) -> str:
        return "signal_d_outlierness"

    def compute(self, X: np.ndarray, **kwargs) -> np.ndarray:
        """Compute feature-space outlierness score vector S_D in [0, 1]^N.

        Args:
            X: Standardized feature matrix of shape (N, D).

        Returns:
            Normalized outlierness score vector of shape (N,).
        """
        signal_d, _ = compute_outlierness_signal(
            X,
            seed=self.seed,
            n_estimators=self.n_estimators,
            n_neighbors=self.n_neighbors,
            isolation_forest_weight=self.isolation_forest_weight,
            lof_weight=self.lof_weight,
        )
        return signal_d


