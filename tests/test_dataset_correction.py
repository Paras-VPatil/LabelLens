"""
Comprehensive Unit & Integration Tests for Dataset Correction & Versioning (TASK 4).
"""

import json
from pathlib import Path
import pytest
import numpy as np

from labellens import __version__
from labellens.ingestion import DataLoader, ingest_dataset
from labellens.correction import (
    apply_label_corrections,
    save_corrected_dataset,
    DatasetVersionManager,
)


def test_valid_corrections_applied_and_immutability(clean_arrays):
    """Tests 1, 2, 3: Valid corrections applied, original X/y immutable, output shape/dtype contract."""
    X, y = clean_arrays
    X_copy = X.copy()
    y_copy = y.copy()

    # Form corrections for index 0 and 1
    new_l0 = 1 - y[0]
    new_l1 = 1 - y[1]
    corrections = [
        {"sample_index": 0, "new_label": new_l0},
        {"sample_index": 1, "new_label": new_l1},
    ]

    X_corr, y_corr, meta = apply_label_corrections(X, y, corrections)

    # 1. Valid corrections applied
    assert y_corr[0] == new_l0
    assert y_corr[1] == new_l1
    assert meta["num_corrections_applied"] == 2
    assert meta["corrected_indices"] == [0, 1]

    # 2. Original X and y remain unchanged
    np.testing.assert_array_equal(X, X_copy)
    np.testing.assert_array_equal(y, y_copy)

    # 3. Shape and dtype
    assert X_corr.shape == X.shape
    assert y_corr.shape == y.shape
    assert y_corr.dtype == y.dtype
    assert X_corr.dtype == X.dtype


def test_out_of_bounds_sample_index_rejected(clean_arrays):
    """Test 4: Invalid or out-of-bounds sample indices (< 0 or >= N) are rejected."""
    X, y = clean_arrays
    N = len(X)

    # Index >= N
    with pytest.raises(ValueError, match="out of bounds"):
        apply_label_corrections(X, y, [{"sample_index": N, "new_label": 0}])

    # Index < 0
    with pytest.raises(ValueError, match="out of bounds"):
        apply_label_corrections(X, y, [{"sample_index": -1, "new_label": 0}])

    # Non-integer index
    with pytest.raises(TypeError, match="sample_index must be an integer"):
        apply_label_corrections(X, y, [{"sample_index": "0", "new_label": 0}])

    # Boolean index explicitly rejected
    with pytest.raises(TypeError, match="sample_index must be an integer"):
        apply_label_corrections(X, y, [{"sample_index": True, "new_label": 0}])


def test_invalid_correction_formats_rejected(clean_arrays):
    """Test 5: Invalid correction formats (missing fields, non-dict records) raise clear errors."""
    X, y = clean_arrays

    # Missing new_label
    with pytest.raises(ValueError, match="missing required keys"):
        apply_label_corrections(X, y, [{"sample_index": 0}])

    # Missing sample_index
    with pytest.raises(ValueError, match="missing required keys"):
        apply_label_corrections(X, y, [{"new_label": 1}])

    # Non-dict record in list
    with pytest.raises(TypeError, match="Each correction item must be a dictionary"):
        apply_label_corrections(X, y, [(0, 1)])

    # Wrong top-level type
    with pytest.raises(TypeError, match="corrections must be a sequence"):
        apply_label_corrections(X, y, "invalid_string")


def test_invalid_label_values_rejected(clean_arrays):
    """Test 6: Invalid new labels outside dataset conventions raise errors."""
    X, y = clean_arrays

    # Negative label
    with pytest.raises(ValueError, match="is invalid for dataset"):
        apply_label_corrections(X, y, [{"sample_index": 0, "new_label": -1}])

    # Label outside allowed classes (for 2-class dataset, class 99 is invalid)
    with pytest.raises(ValueError, match="is invalid for dataset"):
        apply_label_corrections(X, y, [{"sample_index": 0, "new_label": 99}])

    # Non-integer label
    with pytest.raises(TypeError, match="new_label must be an integer"):
        apply_label_corrections(X, y, [{"sample_index": 0, "new_label": 0.5}])


def test_conflicting_corrections_rejected(clean_arrays):
    """Test 7: Conflicting corrections for the same sample raise ValueError."""
    X, y = clean_arrays

    corrections = [
        {"sample_index": 5, "new_label": 0},
        {"sample_index": 5, "new_label": 1},  # Conflicting new_label for same index 5
    ]

    with pytest.raises(ValueError, match="Conflicting corrections detected"):
        apply_label_corrections(X, y, corrections)


def test_duplicate_identical_corrections_deduplicated(clean_arrays):
    """Test 8: Identical duplicate corrections are deduplicated cleanly."""
    X, y = clean_arrays
    new_l = 1 - y[2]

    corrections = [
        {"sample_index": 2, "new_label": new_l},
        {"sample_index": 2, "new_label": new_l},  # Identical duplicate
    ]

    X_corr, y_corr, meta = apply_label_corrections(X, y, corrections)

    assert y_corr[2] == new_l
    assert meta["num_corrections_submitted"] == 2
    assert meta["num_corrections_applied"] == 1
    assert meta["corrected_indices"] == [2]


def test_empty_corrections_handled_safely(clean_arrays):
    """Test 9: Empty correction list is handled safely without error."""
    X, y = clean_arrays

    X_corr, y_corr, meta = apply_label_corrections(X, y, [])

    np.testing.assert_array_equal(X, X_corr)
    np.testing.assert_array_equal(y, y_corr)
    assert meta["num_corrections_applied"] == 0
    assert meta["corrected_indices"] == []


def test_old_label_validation(clean_arrays):
    """Test 10: old_label validation works (correct old_label passes; mismatched old_label raises ValueError)."""
    X, y = clean_arrays
    actual_old = int(y[3])
    new_l = 1 - actual_old

    # Correct old_label passes
    valid_corr = [{"sample_index": 3, "old_label": actual_old, "new_label": new_l}]
    _, y_corr, meta = apply_label_corrections(X, y, valid_corr)
    assert y_corr[3] == new_l

    # Mismatched old_label raises ValueError
    wrong_old = 1 - actual_old
    invalid_corr = [{"sample_index": 3, "old_label": wrong_old, "new_label": new_l}]
    with pytest.raises(ValueError, match="old_label mismatch"):
        apply_label_corrections(X, y, invalid_corr)


def test_correction_history_accuracy(clean_arrays):
    """Test 11: Correction history accurately records old/new labels and is_changed."""
    X, y = clean_arrays
    same_l = int(y[0])  # No-op correction (new_label == old_label)
    new_l = 1 - int(y[1])  # Real change

    corrections = [
        {"sample_index": 0, "new_label": same_l},
        {"sample_index": 1, "new_label": new_l},
    ]

    _, _, meta = apply_label_corrections(X, y, corrections)
    history = meta["correction_history"]

    assert len(history) == 2
    assert history[0]["sample_index"] == 0
    assert history[0]["is_changed"] is False

    assert history[1]["sample_index"] == 1
    assert history[1]["is_changed"] is True
    assert meta["num_corrections_applied"] == 1


def test_metadata_json_serializable(clean_arrays):
    """Test 12: Version metadata and correction history are strictly JSON serializable."""
    X, y = clean_arrays
    corrections = [{"sample_index": 0, "new_label": 1 - y[0], "reason": "Test audit"}]

    _, _, meta = apply_label_corrections(X, y, corrections, metadata={"dataset_name": "test_ds"})

    dumped = json.dumps(meta)
    assert isinstance(dumped, str)
    assert meta["artifact_version"] == f"labellens-v{__version__}"


def test_artifact_persistence(tmp_path, clean_arrays):
    """Tests 13, 14, 15: Artifact persistence with tmp_path, overwrite=False protection, and overwrite=True behavior."""
    X, y = clean_arrays
    corrections = [{"sample_index": 0, "new_label": 1 - y[0]}]

    X_corr, y_corr, meta = apply_label_corrections(X, y, corrections, dataset_name="tmp_dataset")
    output_dir = tmp_path / "corrected" / "tmp_dataset" / meta["version_id"]

    # 13. Save artifacts
    saved_path = save_corrected_dataset(X_corr, y_corr, meta, output_dir, overwrite=False)

    assert saved_path.exists()
    assert (saved_path / "X.npy").exists()
    assert (saved_path / "y.npy").exists()
    assert (saved_path / "manifest.json").exists()
    assert (saved_path / "corrections.json").exists()

    # 14. Protect existing files with overwrite=False
    with pytest.raises(FileExistsError, match="already exists and contains files"):
        save_corrected_dataset(X_corr, y_corr, meta, output_dir, overwrite=False)

    # 15. overwrite=True succeeds
    saved_path2 = save_corrected_dataset(X_corr, y_corr, meta, output_dir, overwrite=True)
    assert saved_path2 == saved_path


def test_deterministic_output(clean_arrays):
    """Test 16: Output version metadata and version_id are deterministic for identical inputs."""
    X, y = clean_arrays
    corrections = [{"sample_index": 10, "new_label": 1 - y[10]}]

    _, _, meta1 = apply_label_corrections(X, y, corrections, parent_version="D_0")
    _, _, meta2 = apply_label_corrections(X, y, corrections, parent_version="D_0")

    # Identical version_id regardless of when executed
    assert meta1["version_id"] == meta2["version_id"]
    assert meta1["corrected_indices"] == meta2["corrected_indices"]


def test_priority_queue_traceability_integration(clean_arrays):
    """Test priority queue metadata traceability integration."""
    X, y = clean_arrays
    corrections = [
        {
            "sample_index": 0,
            "new_label": 1 - y[0],
            "priority_score": 0.95,
            "reviewer_id": "expert_reviewer",
        }
    ]

    _, _, meta = apply_label_corrections(X, y, corrections)
    rec = meta["correction_history"][0]

    assert rec["priority_score"] == 0.95
    assert rec["reviewer_id"] == "expert_reviewer"


def test_dataset_version_manager_integration(clean_arrays):
    """Test DatasetVersionManager class interface integration."""
    X, y = clean_arrays
    vm = DatasetVersionManager()
    vm.register_version("D_0", X, y)

    v1 = vm.apply_corrections("D_0", "D_fixed", {0: 1 - y[0]})

    assert v1["version_id"] == "D_fixed"
    assert v1["y"][0] == 1 - y[0]
    assert np.array_equal(v1["X"], X)
