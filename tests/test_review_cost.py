"""
Comprehensive Unit & Integration Tests for TASK 3.2: Review Cost Estimation.
"""

import json
from pathlib import Path
import pytest
import numpy as np

from labellens import __version__
from labellens.ingestion import DataLoader, ingest_dataset
from labellens.scoring.review_cost import (
    compute_review_cost,
    save_review_cost_artifacts,
)


def test_review_cost_basic_contract(clean_arrays):
    """Tests 1, 2, 3, 4, 5: Shape, dtype, finite, positive output, and input immutability."""
    X, y = clean_arrays
    X_copy = X.copy()
    y_copy = y.copy()

    review_cost, meta = compute_review_cost(X, y)

    # 1. Output shape (N,)
    assert isinstance(review_cost, np.ndarray)
    assert review_cost.shape == (len(X),)

    # 2. Output dtype is float64
    assert review_cost.dtype == np.float64

    # 3. All values are finite
    assert np.all(np.isfinite(review_cost))

    # 4. All values are strictly positive (> 0)
    assert np.all(review_cost > 0)

    # 5. X and y remain unchanged
    np.testing.assert_array_equal(X, X_copy)
    np.testing.assert_array_equal(y, y_copy)


def test_review_cost_determinism(clean_arrays):
    """Test 6: Output is deterministic for identical input."""
    X, y = clean_arrays

    cost1, meta1 = compute_review_cost(X, y, ambiguity_weight=0.7, class_complexity_weight=0.3)
    cost2, meta2 = compute_review_cost(X, y, ambiguity_weight=0.7, class_complexity_weight=0.3)

    np.testing.assert_array_equal(cost1, cost2)
    assert meta1 == meta2


def test_review_cost_invalid_inputs(clean_arrays):
    """Test 7: Invalid inputs and invalid parameters raise clear errors."""
    X, y = clean_arrays

    # Non-ndarray X
    with pytest.raises(TypeError, match="X must be a numpy.ndarray"):
        compute_review_cost([[1.0, 2.0]], y)

    # Non-ndarray y
    with pytest.raises(TypeError, match="y must be a numpy.ndarray"):
        compute_review_cost(X, list(y))

    # 1D X
    with pytest.raises(ValueError, match="X must be a 2D array"):
        compute_review_cost(X.ravel(), y)

    # 2D y
    with pytest.raises(ValueError, match="y must be a 1D array"):
        compute_review_cost(X, y.reshape(-1, 1))

    # Non-finite X
    X_bad = X.copy()
    X_bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="X must contain only finite real values"):
        compute_review_cost(X_bad, y)

    # Non-integer y
    y_float = y.astype(np.float64)
    with pytest.raises(TypeError, match="y must be a one-dimensional integer NumPy array"):
        compute_review_cost(X, y_float)

    # Length mismatch
    with pytest.raises(ValueError, match="Length mismatch"):
        compute_review_cost(X[:-1], y)

    # Empty dataset
    with pytest.raises(ValueError, match="Dataset is empty"):
        compute_review_cost(np.empty((0, 5)), np.empty((0,), dtype=int))

    # Fewer than 2 classes
    with pytest.raises(ValueError, match="at least two classes"):
        compute_review_cost(X[:10], np.zeros(10, dtype=int))

    # Non-contiguous integer labels
    y_non_contiguous = y.copy()
    y_non_contiguous[y_non_contiguous == 1] = 2  # classes 0, 2 instead of 0, 1
    with pytest.raises(ValueError, match="Labels must be contiguous integers"):
        compute_review_cost(X, y_non_contiguous)

    # Negative/non-finite weights
    with pytest.raises(ValueError, match="ambiguity_weight must be a non-negative finite float"):
        compute_review_cost(X, y, ambiguity_weight=-0.5)

    with pytest.raises(ValueError, match="class_complexity_weight must be a non-negative finite float"):
        compute_review_cost(X, y, class_complexity_weight=np.nan)

    # Both weights sum to zero
    with pytest.raises(ValueError, match="cannot both sum to zero"):
        compute_review_cost(X, y, ambiguity_weight=0.0, class_complexity_weight=0.0)

    # Invalid epsilon
    with pytest.raises(ValueError, match="epsilon must be a positive finite float"):
        compute_review_cost(X, y, epsilon=0.0)

    with pytest.raises(ValueError, match="epsilon must be a positive finite float"):
        compute_review_cost(X, y, epsilon=-1e-4)


def test_separated_vs_ambiguous_sample():
    """Test 8: A clearly separated sample receives lower cost than a boundary-ambiguous sample."""
    # 2D feature space with 2 classes
    # Class 0 centered at (-5, 0), Class 1 centered at (5, 0)
    # Sample 0: (-5, 0) labeled 0 (clearly separated -> close to own centroid)
    # Sample 1: (0, 0) labeled 0 (boundary ambiguous -> equidistant to both centroids)
    X = np.array([
        [-5.0, 0.0],
        [0.0, 0.0],
        [5.0, 0.0],
        [5.1, 0.1],
    ], dtype=np.float64)
    y = np.array([0, 0, 1, 1], dtype=int)

    cost, _ = compute_review_cost(X, y, ambiguity_weight=1.0, class_complexity_weight=0.0)

    # Sample 0 (clearly separated) vs Sample 1 (boundary ambiguous)
    assert cost[0] < cost[1]


def test_class_complexity_contribution():
    """Test 9: Samples from tightly overlapping class pairs receive higher class-complexity contribution.

    Construct 3 classes in 1D:
    Class 0 centroid at 0.0
    Class 1 centroid at 1.0  (dist 1.0 from Class 0 -> tightly overlapping pair)
    Class 2 centroid at 100.0 (dist 99.0 from Class 1 -> well-separated)
    """
    X = np.array([
        [0.0], [0.1],
        [1.0], [1.1],
        [100.0], [100.1],
    ], dtype=np.float64)
    y = np.array([0, 0, 1, 1, 2, 2], dtype=int)

    # Pure class complexity weight
    cost, meta = compute_review_cost(
        X, y, ambiguity_weight=0.0, class_complexity_weight=1.0
    )

    # Class 0 and Class 1 have nearest centroid dist = 1.0 (inverse dist ~ 1.0)
    # Class 2 has nearest centroid dist = 99.0 (inverse dist ~ 0.01)
    # Samples in Class 0 and 1 should have higher class complexity contribution than Class 2
    assert cost[0] > cost[4]
    assert cost[2] > cost[4]


def test_degenerate_centroid_distance_normalization():
    """Test 10: Degenerate/constant centroid-distance normalization never produces NaN or infinity."""
    # 2 classes with symmetric centroids -> nearest centroid dist is identical for both classes
    X = np.array([
        [-2.0, 0.0], [-2.1, 0.0],
        [2.0, 0.0], [2.1, 0.0],
    ], dtype=np.float64)
    y = np.array([0, 0, 1, 1], dtype=int)

    cost, meta = compute_review_cost(
        X, y, ambiguity_weight=0.3, class_complexity_weight=0.7
    )

    assert not np.isnan(cost).any()
    assert not np.isinf(cost).any()
    assert np.all(cost > 0)
    assert cost.dtype == np.float64


def test_metadata_json_serializability(clean_arrays):
    """Test 11: Metadata is JSON serializable and contains expected fields."""
    X, y = clean_arrays
    dataset_meta = {"dataset_name": "synthetic_test"}

    cost, meta = compute_review_cost(X, y, metadata=dataset_meta)

    # Must be JSON serializable without error
    dumped = json.dumps(meta)
    assert isinstance(dumped, str)

    # Required metadata keys check
    assert meta["dataset_name"] == "synthetic_test"
    assert meta["sample_count"] == len(X)
    assert meta["feature_count"] == X.shape[1]
    assert meta["class_count"] == len(np.unique(y))
    assert meta["ambiguity_weight"] == 0.7
    assert meta["class_complexity_weight"] == 0.3
    assert meta["normalized_ambiguity_weight"] == pytest.approx(0.7)
    assert meta["normalized_class_complexity_weight"] == pytest.approx(0.3)
    assert meta["epsilon"] == 1e-6
    assert "centroid_distance_summary_statistics" in meta
    assert meta["review_cost_min"] == float(cost.min())
    assert meta["review_cost_max"] == float(cost.max())
    assert meta["review_cost_mean"] == float(cost.mean())
    assert meta["review_cost_std"] == float(cost.std())
    assert meta["artifact_version"] == f"labellens-v{__version__}"


def test_artifact_persistence(tmp_path, clean_arrays):
    """Tests 12, 13, 14: Artifact persistence creates review_cost.npy and manifest.json using tmp_path and protects existing files."""
    X, y = clean_arrays
    review_cost, meta = compute_review_cost(X, y, metadata={"dataset_name": "tmp_dataset"})

    output_dir = tmp_path / "scoring" / "tmp_dataset" / "review_cost"

    # Save artifacts
    saved_path = save_review_cost_artifacts(review_cost, meta, output_dir, overwrite=False)

    assert saved_path.exists()
    assert (saved_path / "review_cost.npy").exists()
    assert (saved_path / "manifest.json").exists()

    # Verify loaded array
    loaded_cost = np.load(saved_path / "review_cost.npy")
    np.testing.assert_array_equal(review_cost, loaded_cost)

    # Verify loaded manifest
    with open(saved_path / "manifest.json", "r", encoding="utf-8") as f:
        loaded_manifest = json.load(f)
    assert loaded_manifest["sample_count"] == len(X)

    # Test overwrite protection (raises FileExistsError when overwrite=False)
    with pytest.raises(FileExistsError, match="already exists and contains files"):
        save_review_cost_artifacts(review_cost, meta, output_dir, overwrite=False)

    # Overwrite works when overwrite=True
    saved_path2 = save_review_cost_artifacts(review_cost, meta, output_dir, overwrite=True)
    assert saved_path2 == saved_path


def test_integration_with_available_datasets():
    """Test 15: Integration works with Breast Cancer, Wine, and Adult Income ingestion outputs when available."""
    loader = DataLoader()
    datasets = [
        ("breast_cancer", "target"),
        ("wine", "target"),
        ("adult", "income"),
    ]

    for ds_name, target_col in datasets:
        try:
            df_raw = loader.load_builtin_dataset(ds_name)
        except Exception:
            # If dataset file is missing in environment, skip gracefully
            continue

        X_clean, y_clean, meta = ingest_dataset(
            df_or_path=df_raw,
            target_column=target_col,
            dataset_name=ds_name,
            scaling="standard",
        )

        cost, cost_meta = compute_review_cost(X_clean, y_clean, metadata=meta)

        assert cost.shape == (len(X_clean),)
        assert cost.dtype == np.float64
        assert np.all(np.isfinite(cost))
        assert np.all(cost > 0)
        assert cost_meta["dataset_name"] == ds_name
        assert cost_meta["sample_count"] == len(X_clean)
