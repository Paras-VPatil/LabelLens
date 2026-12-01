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


def _validate_noise_inputs(
    X: np.ndarray,
    y: np.ndarray,
    noise_rate: float,
    seed: int,
) -> Tuple[int, int]:
    """Validate common array, rate, and seed arguments for noise injection."""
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
    if not isinstance(noise_rate, (float, int)) or not (0.0 < float(noise_rate) < 1.0):
        raise ValueError(f"noise_rate must be strictly in (0, 1), got {noise_rate}.")
    if not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be a valid integer, got {type(seed)}.")
    return N, C


def inject_class_conditional_noise(
    X: np.ndarray,
    y: np.ndarray,
    metadata: Dict[str, Any],
    noise_rate: float,
    seed: int,
    transition_matrix: Union[np.ndarray, None] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Generate asymmetric, class-conditional label noise.

    Unlike uniform noise, class-conditional noise flips labels asymmetrically:
    - Each source class c has an unequal error propensity (asymmetric rates).
    - Target flip classes are weighted by feature-centroid similarity so
      neighboring classes confuse more often than distant classes.
    """
    N, C = _validate_noise_inputs(X, y, noise_rate, seed)
    rng = np.random.default_rng(int(seed))

    X_benchmark = X.copy()
    y_clean = y.copy()
    y_corrupted = y.copy()

    # Build normalized transition propensity matrix T[c, k] for c != k
    if transition_matrix is not None:
        T = np.asarray(transition_matrix, dtype=np.float64).copy()
        if T.shape != (C, C):
            raise ValueError(f"transition_matrix must have shape ({C}, {C}), got {T.shape}.")
        np.fill_diagonal(T, 0.0)
    else:
        # Compute standardized feature centroids per class so adjacent classes confuse more often
        col_std = np.std(X_benchmark, axis=0)
        col_std[col_std < 1e-8] = 1.0
        X_std = (X_benchmark - np.mean(X_benchmark, axis=0)) / col_std
        centroids = np.vstack([np.mean(X_std[y_clean == c], axis=0) for c in range(C)])

        T = np.zeros((C, C), dtype=np.float64)
        for c in range(C):
            # Asymmetric source propensity: tilt weight toward lower class indices or harder pairs
            asym_source_weight = 1.6 if (c % 2 == 0) else 0.7
            for k in range(C):
                if k == c:
                    continue
                dist = float(np.linalg.norm(centroids[c] - centroids[k]))
                similarity = np.exp(-dist / max(1.0, np.sqrt(X_benchmark.shape[1])))
                T[c, k] = asym_source_weight * similarity

    K = int(round(float(noise_rate) * N))
    class_indices = {c: np.where(y_clean == c)[0] for c in range(C)}
    row_weights = T.sum(axis=1)
    # Per-sample flip probability proportional to its source class propensity
    sample_weights = np.array([row_weights[int(lbl)] for lbl in y_clean], dtype=np.float64)
    if sample_weights.sum() <= 0:
        sample_weights = np.ones(N, dtype=np.float64)
    sample_probs = sample_weights / sample_weights.sum()

    selected = rng.choice(N, size=min(K, N), replace=False, p=sample_probs)
    for idx in selected:
        c = int(y_clean[idx])
        target_weights = T[c].copy()
        target_weights[c] = 0.0
        if target_weights.sum() <= 0:
            others = [k for k in range(C) if k != c]
            y_corrupted[idx] = int(rng.choice(others))
        else:
            probs_k = target_weights / target_weights.sum()
            y_corrupted[idx] = int(rng.choice(C, p=probs_k))

    error_mask = y_corrupted != y_clean
    dataset_name = metadata.get("dataset_name", "dataset") if isinstance(metadata, dict) else "dataset"
    benchmark_metadata = {
        "dataset_name": str(dataset_name),
        "noise_type": "class_conditional",
        "sample_count": int(N),
        "feature_count": int(X.shape[1]),
        "class_count": int(C),
        "seed": int(seed),
        "requested_noise_rate": float(noise_rate),
        "achieved_noise_rate": float(error_mask.sum() / N),
        "exact_corrupted_samples": int(error_mask.sum()),
        "transition_weights": T.round(4).tolist(),
        "artifact_version": f"labellens-v{__version__}",
    }
    return X_benchmark, y_clean, y_corrupted, error_mask, benchmark_metadata


def inject_instance_dependent_noise(
    X: np.ndarray,
    y: np.ndarray,
    metadata: Dict[str, Any],
    noise_rate: float,
    seed: int,
    boundary_sharpness: float = 3.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Generate instance/boundary-dependent label noise.

    Samples closer to the decision boundary (small margin between true class
    probability and strongest competing class) receive much higher flip probability,
    and flip to their strongest competing class. This mimics real annotator confusion
    on ambiguous boundary cases.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    N, C = _validate_noise_inputs(X, y, noise_rate, seed)
    rng = np.random.default_rng(int(seed))

    X_benchmark = X.copy()
    y_clean = y.copy()
    y_corrupted = y.copy()

    # Estimate decision-boundary margin using regularized linear model on clean features
    X_scaled = StandardScaler().fit_transform(X_benchmark)
    clf = LogisticRegression(C=1.0, max_iter=500, random_state=int(seed))
    clf.fit(X_scaled, y_clean)
    probs = clf.predict_proba(X_scaled)

    # Margin = P(y_clean | x) - max_{k != y_clean} P(k | x)
    margins = np.zeros(N, dtype=np.float64)
    nearest_competitor = np.zeros(N, dtype=np.int64)
    for i in range(N):
        c = int(y_clean[i])
        p_true = float(probs[i, c])
        other_probs = probs[i].copy()
        other_probs[c] = -1.0
        comp = int(np.argmax(other_probs))
        margins[i] = p_true - float(other_probs[comp])
        nearest_competitor[i] = comp

    # Lower margin => much higher corruption probability
    raw_weights = np.exp(-float(boundary_sharpness) * np.clip(margins, -1.0, 1.0))
    sample_probs = raw_weights / raw_weights.sum()

    K = int(round(float(noise_rate) * N))
    selected = rng.choice(N, size=min(K, N), replace=False, p=sample_probs)
    for idx in selected:
        y_corrupted[idx] = int(nearest_competitor[idx])

    error_mask = y_corrupted != y_clean
    dataset_name = metadata.get("dataset_name", "dataset") if isinstance(metadata, dict) else "dataset"
    benchmark_metadata = {
        "dataset_name": str(dataset_name),
        "noise_type": "instance_dependent",
        "sample_count": int(N),
        "feature_count": int(X.shape[1]),
        "class_count": int(C),
        "seed": int(seed),
        "requested_noise_rate": float(noise_rate),
        "achieved_noise_rate": float(error_mask.sum() / N),
        "exact_corrupted_samples": int(error_mask.sum()),
        "mean_corrupted_margin": float(np.mean(margins[error_mask])) if error_mask.any() else 0.0,
        "mean_clean_margin": float(np.mean(margins[~error_mask])) if (~error_mask).any() else 0.0,
        "artifact_version": f"labellens-v{__version__}",
    }
    return X_benchmark, y_clean, y_corrupted, error_mask, benchmark_metadata


def generate_corrupted_dataset(
    X: np.ndarray,
    y: np.ndarray,
    metadata: Dict[str, Any],
    noise_rate: float,
    seed: int,
    noise_type: str = "uniform",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Dispatch helper across 'uniform', 'class_conditional', and 'instance_dependent' noise."""
    ntype = noise_type.lower().strip()
    if ntype == "uniform":
        return create_corrupted_benchmark(X, y, metadata, noise_rate, seed)
    if ntype in ("class_conditional", "asymmetric"):
        return inject_class_conditional_noise(X, y, metadata, noise_rate, seed)
    if ntype in ("instance_dependent", "boundary", "boundary_targeted", "instance"):
        return inject_instance_dependent_noise(X, y, metadata, noise_rate, seed)
    raise ValueError(f"Unsupported noise_type '{noise_type}'. Choose 'uniform', 'class_conditional', or 'instance_dependent'.")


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

    def inject_class_conditional(
        self, X: np.ndarray, y: np.ndarray, noise_rate: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Inject asymmetric class-conditional label noise."""
        _, _, y_corrupted, error_mask, _ = inject_class_conditional_noise(
            X, y, {"dataset_name": "synthetic"}, noise_rate, self.random_state
        )
        return y_corrupted, error_mask

    def inject_instance_dependent(
        self, X: np.ndarray, y: np.ndarray, noise_rate: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Inject instance/boundary-dependent label noise."""
        _, _, y_corrupted, error_mask, _ = inject_instance_dependent_noise(
            X, y, {"dataset_name": "synthetic"}, noise_rate, self.random_state
        )
        return y_corrupted, error_mask
