"""
Comprehensive Unit Tests for Signal D: Isolation Forest / LOF Feature-Space Outlierness (TASK-006).
"""

import json
from pathlib import Path
import pytest
import numpy as np
from labellens import __version__
from labellens.ingestion import DataLoader, ingest_dataset
from labellens.signals.signal_d_outlierness import (
    OutliernessSignal,
    compute_outlierness_signal,
    save_signal_d_artifacts,
)


def test_signal_d_basic_properties(clean_arrays):
    X, _ = clean_arrays
    X_copy = X.copy()

    s_d, meta = compute_outlierness_signal(
        X,
        seed=42,
        n_estimators=100,
        n_neighbors=15,
        isolation_forest_weight=0.5,
        lof_weight=0.5,
    )

    # 1. Output shape (N,), dtype float64, finite, range [0, 1]
    assert isinstance(s_d, np.ndarray)
    assert s_d.shape == (len(X),)
    assert s_d.dtype == np.float64
    assert np.isfinite(s_d).all()
    assert (s_d >= 0.0).all() and (s_d <= 1.0).all()

    # 2. Input immutability
    np.testing.assert_array_equal(X, X_copy)

    # 3. Metadata content and JSON serializability
    assert meta["sample_count"] == len(X)
    assert meta["feature_count"] == X.shape[1]
    assert meta["seed"] == 42
    assert meta["n_estimators"] == 100
    assert meta["isolation_forest_estimators"] == 100
    assert meta["requested_lof_neighbors"] == 15
    assert meta["effective_lof_neighbors"] == min(15, len(X) - 1)
    assert meta["isolation_forest_weight"] == 0.5
    assert meta["lof_weight"] == 0.5
    assert meta["normalized_isolation_forest_weight"] == pytest.approx(0.5)
    assert meta["normalized_lof_weight"] == pytest.approx(0.5)
    assert meta["artifact_version"] == f"labellens-v{__version__}"

    serialized = json.dumps(meta)
    assert isinstance(serialized, str)


def test_signal_d_determinism(clean_arrays):
    X, _ = clean_arrays

    s_d1, _ = compute_outlierness_signal(X, seed=42, n_estimators=100)
    s_d2, _ = compute_outlierness_signal(X, seed=42, n_estimators=100)
    s_d_diff_seed, _ = compute_outlierness_signal(X, seed=123, n_estimators=100)

    # Same seed -> exact same output
    np.testing.assert_array_equal(s_d1, s_d2)

    # Different seed may vary for Isolation Forest
    assert not np.array_equal(s_d1, s_d_diff_seed) or len(X) < 5


def test_effective_neighbor_capping():
    # Dataset with 5 samples -> N-1 = 4
    X = np.random.default_rng(42).normal(size=(5, 3))

    s_d, meta = compute_outlierness_signal(X, n_neighbors=50)

    assert meta["requested_lof_neighbors"] == 50
    assert meta["effective_lof_neighbors"] == 4
    assert meta["effective_n_neighbors"] == 4
    assert len(s_d) == 5
    assert s_d.dtype == np.float64


def test_class_wrapper_equivalence(clean_arrays):
    X, _ = clean_arrays

    signal_obj = OutliernessSignal(
        seed=42,
        n_estimators=150,
        n_neighbors=12,
        isolation_forest_weight=0.6,
        lof_weight=0.4,
    )
    s_d_class = signal_obj.compute(X)

    s_d_func, _ = compute_outlierness_signal(
        X,
        seed=42,
        n_estimators=150,
        n_neighbors=12,
        isolation_forest_weight=0.6,
        lof_weight=0.4,
    )

    np.testing.assert_array_equal(s_d_class, s_d_func)
    assert signal_obj.name == "signal_d_outlierness"


def test_constant_feature_normalization():
    # Constant matrix: all rows identical
    X_const = np.ones((20, 5), dtype=np.float64)

    s_d, meta = compute_outlierness_signal(X_const, seed=42)

    assert s_d.shape == (20,)
    assert (s_d == 0.0).all()
    assert meta["score_min"] == 0.0
    assert meta["score_max"] == 0.0
    assert meta["score_mean"] == 0.0


def test_controlled_synthetic_distant_outliers():
    rng = np.random.default_rng(42)

    # Dense cluster of 50 normal samples around (0, 0)
    dense_cluster = rng.normal(loc=0.0, scale=0.1, size=(50, 2))

    # 3 distant outliers far away
    outliers = np.array([
        [100.0, 100.0],
        [-100.0, -100.0],
        [100.0, -100.0],
    ])

    X = np.vstack([dense_cluster, outliers])
    s_d, _ = compute_outlierness_signal(X, seed=42, n_neighbors=15)

    dense_scores = s_d[:50]
    outlier_scores = s_d[50:]

    # Distant outliers must have significantly higher average outlierness score than dense cluster
    assert outlier_scores.mean() > dense_scores.mean() + 0.3
    # Distant outliers should receive very high scores (close to 1.0)
    assert (outlier_scores > 0.7).all()


def test_validation_errors(clean_arrays):
    X, _ = clean_arrays

    # Non 2D X
    with pytest.raises(ValueError, match="2D numpy array"):
        compute_outlierness_signal(X.ravel())

    # N < 3
    with pytest.raises(ValueError, match="at least 3 samples"):
        compute_outlierness_signal(X[:2])

    # NaN / Inf in X
    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        compute_outlierness_signal(X_nan)

    X_inf = X.copy()
    X_inf[0, 0] = np.inf
    with pytest.raises(ValueError, match="NaN or infinite"):
        compute_outlierness_signal(X_inf)

    # Invalid seed (boolean, string)
    with pytest.raises(TypeError, match="seed must be an integer"):
        compute_outlierness_signal(X, seed=True)  # type: ignore

    with pytest.raises(TypeError, match="seed must be an integer"):
        compute_outlierness_signal(X, seed="42")  # type: ignore

    # Invalid n_estimators (non-int, <= 0)
    with pytest.raises(TypeError, match="n_estimators must be an integer"):
        compute_outlierness_signal(X, n_estimators=True)  # type: ignore

    with pytest.raises(ValueError, match="positive integer"):
        compute_outlierness_signal(X, n_estimators=0)

    with pytest.raises(ValueError, match="positive integer"):
        compute_outlierness_signal(X, n_estimators=-10)

    # Invalid n_neighbors (non-int, < 2)
    with pytest.raises(TypeError, match="n_neighbors must be an integer"):
        compute_outlierness_signal(X, n_neighbors=10.5)  # type: ignore

    with pytest.raises(ValueError, match="n_neighbors must be an integer >= 2"):
        compute_outlierness_signal(X, n_neighbors=1)

    # Invalid weights (negative, non-numeric, infinite, zero sum)
    with pytest.raises(ValueError, match="non-negative"):
        compute_outlierness_signal(X, isolation_forest_weight=-0.5)

    with pytest.raises(ValueError, match="non-negative"):
        compute_outlierness_signal(X, lof_weight=-0.1)

    with pytest.raises(TypeError, match="must be a finite number"):
        compute_outlierness_signal(X, isolation_forest_weight="0.5")  # type: ignore

    with pytest.raises(ValueError, match="must be finite"):
        compute_outlierness_signal(X, isolation_forest_weight=np.nan)

    with pytest.raises(ValueError, match="Sum of isolation_forest_weight and lof_weight"):
        compute_outlierness_signal(X, isolation_forest_weight=0.0, lof_weight=0.0)


def test_persistence_and_overwrite(tmp_path, clean_arrays):
    X, _ = clean_arrays
    s_d, meta = compute_outlierness_signal(X, seed=42)

    out_dir = tmp_path / "signals" / "sample" / "signal_d" / "seed_42"

    saved_path = save_signal_d_artifacts(s_d, meta, out_dir, overwrite=False)
    assert saved_path.exists()
    assert (saved_path / "signal_d.npy").exists()
    assert (saved_path / "manifest.json").exists()

    # Reload check
    loaded_s_d = np.load(saved_path / "signal_d.npy")
    with open(saved_path / "manifest.json", "r", encoding="utf-8") as f:
        loaded_meta = json.load(f)

    np.testing.assert_array_equal(loaded_s_d, s_d)
    assert loaded_meta == meta

    # Overwrite protection
    with pytest.raises(FileExistsError):
        save_signal_d_artifacts(s_d, meta, out_dir, overwrite=False)

    # Explicit overwrite
    save_signal_d_artifacts(s_d, meta, out_dir, overwrite=True)


@pytest.mark.parametrize("dataset_name", ["breast_cancer", "wine"])
def test_signal_d_on_builtin_datasets(dataset_name):
    loader = DataLoader()
    df = loader.load_builtin_dataset(dataset_name)
    target_col = "income" if dataset_name == "adult" else "target"
    X_clean, y_clean, metadata = ingest_dataset(df, target_column=target_col, dataset_name=dataset_name)

    s_d, meta = compute_outlierness_signal(
        X=X_clean,
        seed=42,
        n_estimators=100,
        n_neighbors=20,
        metadata=metadata,
    )

    assert isinstance(s_d, np.ndarray)
    assert s_d.shape == (len(y_clean),)
    assert s_d.dtype == np.float64
    assert np.isfinite(s_d).all()
    assert (s_d >= 0.0).all() and (s_d <= 1.0).all()

    assert meta["dataset_name"] == dataset_name
    assert meta["sample_count"] == len(y_clean)
    assert meta["feature_count"] == X_clean.shape[1]
    assert meta["seed"] == 42


@pytest.mark.slow
def test_signal_d_on_adult_dataset():
    loader = DataLoader()
    df = loader.load_builtin_dataset("adult")
    X_clean, y_clean, metadata = ingest_dataset(df, target_column="income", dataset_name="adult")

    s_d, meta = compute_outlierness_signal(
        X=X_clean,
        seed=42,
        n_estimators=100,
        n_neighbors=20,
        metadata=metadata,
    )

    assert isinstance(s_d, np.ndarray)
    assert s_d.shape == (len(y_clean),)
    assert s_d.dtype == np.float64
    assert np.isfinite(s_d).all()
    assert (s_d >= 0.0).all() and (s_d <= 1.0).all()
    assert meta["dataset_name"] == "adult"
    assert meta["sample_count"] == len(y_clean)
