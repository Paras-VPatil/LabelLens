"""
Label Noise Injector for creating controlled corrupted benchmark datasets (TASK-003).
"""

from typing import Dict, Tuple, Any, Union
import numpy as np
from labellens import __version__


def create_corrupted_benchmark(
    X: np.ndarray,
    y: np.ndarray,
    metadata: Dict[str, Any],
    noise_rate: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Generate a reproducible, class-aware corrupted-label benchmark dataset.

    Args:
        X: Feature matrix of shape (N, D).
        y: True clean labels of shape (N,) with contiguous integer classes 0..C-1.
        metadata: Dataset metadata dictionary.
        noise_rate: Proportion of labels to corrupt (must be 0.05, 0.10, or 0.20).
        seed: Random seed for deterministic generation.

    Returns:
        Tuple of (X_benchmark, y_clean, y_corrupted, error_mask, benchmark_metadata).
    """
    # 1. Validation checks
    if not isinstance(X, np.ndarray) or X.ndim != 2:
        raise ValueError("X must be a 2D numpy array.")

    if not isinstance(y, np.ndarray) or y.ndim != 1:
        raise ValueError("y must be a 1D numpy array.")

    if len(X) != len(y):
        raise ValueError(f"X and y must have equal length, got len(X)={len(X)} and len(y)={len(y)}.")

    N = len(y)
    if N == 0:
        raise ValueError("Dataset cannot be empty.")

    if not np.issubdtype(y.dtype, np.integer):
        raise ValueError("y.dtype must be an integer dtype.")

    classes = np.unique(y)
    C = len(classes)
    if C < 2:
        raise ValueError(f"Dataset must contain at least two classes, got {C}.")

    if not np.array_equal(classes, np.arange(C)):
        raise ValueError("Labels must be contiguous integers from 0 to C-1.")

    if not isinstance(noise_rate, (float, int)) or not any(abs(noise_rate - r) < 1e-9 for r in (0.05, 0.10, 0.20)):
        raise ValueError(f"noise_rate must be exactly one of {{0.05, 0.10, 0.20}}, got {noise_rate}.")

    if not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be a valid integer, got {type(seed)}.")

    # 2. Immutability copies
    X_benchmark = X.copy()
    y_clean = y.copy()
    y_corrupted = y.copy()

    # 3. Calculate exact corruption count K
    K = int(round(noise_rate * N))

    # 4. Class-aware quota allocation
    class_counts = {int(c): int((y_clean == c).sum()) for c in range(C)}
    ideal_quotas = {c: K * (class_counts[c] / N) for c in range(C)}
    floor_allocations = {c: int(np.floor(ideal_quotas[c])) for c in range(C)}
    remainders = {c: ideal_quotas[c] - floor_allocations[c] for c in range(C)}

    allocated_sum = sum(floor_allocations.values())
    remaining = K - allocated_sum

    allocations = floor_allocations.copy()

    if remaining > 0:
        # Sort classes primarily by remainder descending, secondarily by class label ascending
        sorted_classes = sorted(range(C), key=lambda c: (-remainders[c], c))
        for c in sorted_classes[:remaining]:
            allocations[c] += 1

    # Ensure allocations do not exceed class counts
    for c in range(C):
        if allocations[c] > class_counts[c]:
            allocations[c] = class_counts[c]

    # 5. Seeded RNG corruption
    rng = np.random.default_rng(int(seed))
    corrupted_indices = []

    for c in range(C):
        k_c = allocations[c]
        if k_c > 0:
            c_indices = np.where(y_clean == c)[0]
            selected = rng.choice(c_indices, size=k_c, replace=False)
            corrupted_indices.extend(selected)

            if C == 2:
                # Binary flip
                for idx in selected:
                    y_corrupted[idx] = 1 - c
            else:
                # Multiclass uniform pick from remaining valid classes
                other_classes = [other for other in range(C) if other != c]
                for idx in selected:
                    y_corrupted[idx] = int(rng.choice(other_classes))

    error_mask = (y_corrupted != y_clean)
    assert error_mask.dtype == bool
    assert error_mask.shape == (N,)
    assert error_mask.sum() == K, f"Expected {K} corrupted samples, got {error_mask.sum()}"

    # 6. Metadata Manifest construction
    dataset_name = metadata.get("dataset_name", "dataset") if isinstance(metadata, dict) else "dataset"
    clean_counts = {str(c): int((y_clean == c).sum()) for c in range(C)}
    corrupted_counts = {str(c): int((y_corrupted == c).sum()) for c in range(C)}

    benchmark_metadata = {
        "dataset_name": str(dataset_name),
        "sample_count": int(N),
        "feature_count": int(X.shape[1]),
        "class_count": int(C),
        "seed": int(seed),
        "requested_noise_rate": float(noise_rate),
        "achieved_noise_rate": float(K / N),
        "exact_number_of_corrupted_samples": int(K),
        "exact_corrupted_samples": int(K),
        "clean_class_distribution": clean_counts,
        "corrupted_class_distribution": corrupted_counts,
        "artifact_version": f"labellens-v{__version__}",
    }

    return X_benchmark, y_clean, y_corrupted, error_mask, benchmark_metadata


class LabelNoiseInjector:
    """Injects controlled synthetic label noise into clean datasets."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    def inject_uniform_noise(
        self, y: np.ndarray, noise_rate: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Inject label noise using class-aware create_corrupted_benchmark helper."""
        N = len(y)
        X_dummy = np.zeros((N, 1), dtype=np.float64)
        metadata = {"dataset_name": "synthetic"}
        _, _, y_corrupted, error_mask, _ = create_corrupted_benchmark(
            X_dummy, y, metadata, noise_rate, self.random_state
        )
        return y_corrupted, error_mask
