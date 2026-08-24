"""
Comprehensive Unit Tests for Signal B: k-NN Feature-Space Neighborhood Disagreement (TASK-005).
"""

import json
from pathlib import Path
import pytest
import numpy as np
from labellens import __version__
from labellens.ingestion import DataLoader, ingest_dataset
from labellens.signals.neighborhood import (
    compute_neighborhood_disagreement,
    save_signal_b_artifacts,
    NeighborhoodDisagreementSignal,
)


def test_signal_b_basic_properties(clean_arrays):
    X, y = clean_arrays
    X_copy = X.copy()
    y_copy = y.copy()

    s_b, meta = compute_neighborhood_disagreement(X, y, n_neighbors=10, metric="euclidean")

    # Contract checks
    assert isinstance(s_b, np.ndarray)
    assert s_b.shape == (len(y),)
    assert s_b.dtype == np.float64
    assert np.isfinite(s_b).all()
    assert (s_b >= 0.0).all() and (s_b <= 1.0).all()

    # Immutability
    np.testing.assert_array_equal(X, X_copy)
    np.testing.assert_array_equal(y, y_copy)

    # Metadata checks
    assert meta["sample_count"] == len(y)
    assert meta["feature_count"] == X.shape[1]
    assert meta["requested_k"] == 10
    assert meta["effective_k"] == 10
    assert meta["distance_metric"] == "euclidean"
    assert meta["artifact_version"] == f"labellens-v{__version__}"

    # JSON serializability
    serialized = json.dumps(meta)
    assert isinstance(serialized, str)


def test_effective_k_capping():
    # Dataset with 5 samples -> N-1 = 4
    X = np.random.default_rng(42).normal(size=(5, 3))
    y = np.array([0, 0, 1, 1, 0], dtype=int)

    s_b, meta = compute_neighborhood_disagreement(X, y, n_neighbors=20)

    assert meta["requested_k"] == 20
    assert meta["effective_k"] == 4
    assert len(s_b) == 5
    assert s_b.dtype == np.float64


def test_well_separated_clusters():
    # Construct 2 well-separated clusters
    rng = np.random.default_rng(42)
    cluster0 = rng.normal(loc=-10.0, scale=0.1, size=(20, 2))
    cluster1 = rng.normal(loc=+10.0, scale=0.1, size=(20, 2))

    X = np.vstack([cluster0, cluster1])
    y = np.array([0] * 20 + [1] * 20, dtype=int)

    s_b, meta = compute_neighborhood_disagreement(X, y, n_neighbors=5)

    # In clean well-separated clusters, nearest neighbors share identical labels
    assert (s_b == 0.0).all()
    assert meta["score_mean"] == 0.0


def test_mislabeled_outlier_detection():
    rng = np.random.default_rng(42)
    c0 = rng.normal(loc=-10.0, scale=0.1, size=(20, 2))
    c1 = rng.normal(loc=+10.0, scale=0.1, size=(20, 2))

    X = np.vstack([c0, c1])
    y = np.array([0] * 20 + [1] * 20, dtype=int)

    # Flip label of sample at index 25 (which belongs to Cluster 1 at +10) to 0
    y[25] = 0

    s_b, _ = compute_neighborhood_disagreement(X, y, n_neighbors=5)

    # Sample 25 is surrounded by class 1 points, but labeled 0 -> high disagreement (1.0)
    assert s_b[25] == 1.0
    # Other samples in cluster 1 still have 0.0 disagreement except those who list 25 as a neighbor
    assert s_b[0] == 0.0


def test_validation_errors(clean_arrays):
    X, y = clean_arrays

    # Non 2D X
    with pytest.raises(ValueError, match="2D numpy array"):
        compute_neighborhood_disagreement(X.ravel(), y)

    # Non 1D y
    with pytest.raises(ValueError, match="1D numpy array"):
        compute_neighborhood_disagreement(X, y.reshape(-1, 1))

    # Length mismatch
    with pytest.raises(ValueError, match="Length mismatch"):
        compute_neighborhood_disagreement(X[:-1], y)

    # Fewer than 3 samples
    with pytest.raises(ValueError, match="at least 3 samples"):
        compute_neighborhood_disagreement(X[:2], y[:2])

    # NaN or Inf in X
    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        compute_neighborhood_disagreement(X_nan, y)

    X_inf = X.copy()
    X_inf[0, 0] = np.inf
    with pytest.raises(ValueError, match="NaN or infinite"):
        compute_neighborhood_disagreement(X_inf, y)

    # Non integer y
    with pytest.raises(ValueError, match="integer dtype"):
        compute_neighborhood_disagreement(X, y.astype(float))

    # Non contiguous labels
    y_non_contig = np.where(y == 1, 2, 0)
    with pytest.raises(ValueError, match="contiguous integers"):
        compute_neighborhood_disagreement(X, y_non_contig)

    # Invalid n_neighbors
    with pytest.raises(ValueError, match="n_neighbors must be an integer"):
        compute_neighborhood_disagreement(X, y, n_neighbors=0)


def test_neighborhood_signal_class_wrapper(clean_arrays):
    X, y = clean_arrays
    signal = NeighborhoodDisagreementSignal(n_neighbors=5, metric="euclidean")
    assert signal.name == "signal_b_neighborhood"

    scores = signal.compute(X, y)
    assert isinstance(scores, np.ndarray)
    assert scores.shape == (len(y),)
    assert scores.dtype == np.float64
    assert (scores >= 0.0).all() and (scores <= 1.0).all()


def test_persistence_and_overwrite(tmp_path, clean_arrays):
    X, y = clean_arrays
    s_b, meta = compute_neighborhood_disagreement(X, y, n_neighbors=10)

    out_dir = tmp_path / "signals" / "sample" / "signal_b"

    saved_path = save_signal_b_artifacts(s_b, meta, out_dir, overwrite=False)
    assert saved_path.exists()
    assert (saved_path / "signal_b.npy").exists()
    assert (saved_path / "manifest.json").exists()

    # Verify reloading
    loaded_s_b = np.load(saved_path / "signal_b.npy")
    with open(saved_path / "manifest.json", "r", encoding="utf-8") as f:
        loaded_meta = json.load(f)

    np.testing.assert_array_equal(loaded_s_b, s_b)
    assert loaded_meta == meta

    # Overwrite protection
    with pytest.raises(FileExistsError):
        save_signal_b_artifacts(s_b, meta, out_dir, overwrite=False)

    save_signal_b_artifacts(s_b, meta, out_dir, overwrite=True)


@pytest.mark.parametrize("dataset_name", ["breast_cancer", "wine", "adult"])
def test_signal_b_on_builtin_datasets(dataset_name):
    loader = DataLoader()
    df = loader.load_builtin_dataset(dataset_name)
    target_col = "income" if dataset_name == "adult" else "target"
    X_clean, y_clean, metadata = ingest_dataset(df, target_column=target_col, dataset_name=dataset_name)

    s_b, meta = compute_neighborhood_disagreement(
        X=X_clean,
        y=y_clean,
        n_neighbors=10,
        metadata=metadata,
    )

    assert isinstance(s_b, np.ndarray)
    assert s_b.shape == (len(y_clean),)
    assert s_b.dtype == np.float64
    assert np.isfinite(s_b).all()
    assert (s_b >= 0.0).all() and (s_b <= 1.0).all()

    assert meta["dataset_name"] == dataset_name
    assert meta["sample_count"] == len(y_clean)
    assert meta["feature_count"] == X_clean.shape[1]
    assert meta["requested_k"] == 10
