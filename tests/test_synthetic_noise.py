"""
Comprehensive Unit Tests for Synthetic Noise Generation and Benchmark Suite Generation (TASK-003).
"""

import json
from pathlib import Path
import pytest
import numpy as np
import pandas as pd
from labellens import __version__
from labellens.ingestion import DataLoader, ingest_dataset
from labellens.synthetic.noise_generator import (
    LabelNoiseInjector,
    create_corrupted_benchmark,
)
from labellens.synthetic.benchmark_suites import (
    BenchmarkSuiteGenerator,
    save_benchmark_artifacts,
    generate_dataset_benchmarks,
)


def test_existing_noise_injector(clean_arrays):
    _, y = clean_arrays
    injector = LabelNoiseInjector(random_state=42)
    y_noisy, mask = injector.inject_uniform_noise(y, noise_rate=0.10)

    assert len(y_noisy) == len(y)
    assert mask.sum() == int(round(len(y) * 0.10))
    assert (y_noisy[mask] != y[mask]).all()


def test_existing_benchmark_suite_generation():
    gen = BenchmarkSuiteGenerator(random_state=42)
    suite = gen.generate_synthetic_suite(n_samples=100, noise_rates=[0.05, 0.10, 0.20])

    assert "5%" in suite["noise_levels"]
    assert "10%" in suite["noise_levels"]
    assert "20%" in suite["noise_levels"]


@pytest.mark.parametrize("dataset_name", ["breast_cancer", "wine"])
@pytest.mark.parametrize("noise_rate", [0.05, 0.10, 0.20])
def test_create_corrupted_benchmark_datasets(dataset_name, noise_rate):
    loader = DataLoader()
    df = loader.load_builtin_dataset(dataset_name)
    X_raw, y_raw, meta = ingest_dataset(df, target_column="target", dataset_name=dataset_name)

    X_copy = X_raw.copy()
    y_copy = y_raw.copy()

    X_bm, y_clean, y_corr, mask, manifest = create_corrupted_benchmark(
        X=X_raw,
        y=y_raw,
        metadata=meta,
        noise_rate=noise_rate,
        seed=42,
    )

    # Immutability
    np.testing.assert_array_equal(X_raw, X_copy)
    np.testing.assert_array_equal(y_raw, y_copy)

    # Outputs equality & types
    np.testing.assert_array_equal(X_bm, X_raw)
    np.testing.assert_array_equal(y_clean, y_raw)
    assert mask.dtype == bool
    assert mask.shape == (len(y_raw),)

    # Exact corruption count
    expected_k = int(round(noise_rate * len(y_raw)))
    assert mask.sum() == expected_k

    # Corrupted values differ from clean values
    assert (y_corr[mask] != y_clean[mask]).all()

    # Corrupted labels remain in valid range 0..C-1
    C = meta["num_classes"]
    assert np.all((y_corr >= 0) & (y_corr < C))

    # Manifest checks
    assert manifest["dataset_name"] == dataset_name
    assert manifest["sample_count"] == len(y_raw)
    assert manifest["feature_count"] == X_raw.shape[1]
    assert manifest["class_count"] == C
    assert manifest["seed"] == 42
    assert manifest["requested_noise_rate"] == noise_rate
    assert manifest["exact_number_of_corrupted_samples"] == expected_k
    assert manifest["artifact_version"] == f"labellens-v{__version__}"

    # JSON serializability
    serialized = json.dumps(manifest)
    assert isinstance(serialized, str)


def test_adult_benchmark_generation():
    loader = DataLoader()
    df = loader.load_builtin_dataset("adult")
    X_clean, y_clean, meta = ingest_dataset(df, target_column="income", dataset_name="adult")

    for noise_rate in [0.05, 0.10, 0.20]:
        X_bm, y_c, y_corr, mask, manifest = create_corrupted_benchmark(
            X=X_clean,
            y=y_clean,
            metadata=meta,
            noise_rate=noise_rate,
            seed=42,
        )

        expected_k = int(round(noise_rate * len(y_clean)))
        assert mask.sum() == expected_k
        assert (y_corr[mask] != y_c[mask]).all()
        assert np.all((y_corr >= 0) & (y_corr < 2))


def test_determinism_and_seed_variation(clean_arrays):
    X, y = clean_arrays
    meta = {"dataset_name": "synthetic"}

    # Same seed -> identical
    X1, yc1, ycorr1, mask1, meta1 = create_corrupted_benchmark(X, y, meta, 0.10, seed=42)
    X2, yc2, ycorr2, mask2, meta2 = create_corrupted_benchmark(X, y, meta, 0.10, seed=42)

    np.testing.assert_array_equal(ycorr1, ycorr2)
    np.testing.assert_array_equal(mask1, mask2)
    assert meta1 == meta2

    # Different seeds -> different selected rows
    _, _, ycorr3, mask3, _ = create_corrupted_benchmark(X, y, meta, 0.10, seed=999)
    assert not np.array_equal(mask1, mask3)


def test_class_aware_remainder_distribution():
    # Construct 20 samples: 12 of class 0, 8 of class 1.
    X = np.zeros((20, 2), dtype=np.float64)
    y = np.array([0] * 12 + [1] * 8, dtype=int)
    meta = {"dataset_name": "class_aware_test"}

    # noise_rate = 0.05 -> K = round(0.05 * 20) = 1 label.
    # Class 0 quota = 1 * 12/20 = 0.6 -> floor 0, remainder 0.6.
    # Class 1 quota = 1 * 8/20 = 0.4 -> floor 0, remainder 0.4.
    # Class 0 has larger remainder -> selected.
    _, y_c, y_corr, mask, _ = create_corrupted_benchmark(X, y, meta, noise_rate=0.05, seed=42)

    assert mask.sum() == 1
    corrupted_idx = np.where(mask)[0][0]
    assert y[corrupted_idx] == 0


def test_persistence_and_overwrite(tmp_path):
    loader = DataLoader()
    df = loader.load_builtin_dataset("wine")
    X_clean, y_clean, meta = ingest_dataset(df, target_column="target", dataset_name="wine")

    X_bm, y_c, y_corr, mask, manifest = create_corrupted_benchmark(
        X_clean, y_clean, meta, noise_rate=0.10, seed=42
    )

    output_dir = tmp_path / "benchmarks" / "wine" / "noise_10" / "seed_42"

    saved_path = save_benchmark_artifacts(
        X_bm, y_c, y_corr, mask, manifest, output_dir, overwrite=False
    )
    assert saved_path.exists()
    assert (saved_path / "X.npy").exists()
    assert (saved_path / "y_clean.npy").exists()
    assert (saved_path / "y_corrupted.npy").exists()
    assert (saved_path / "error_mask.npy").exists()
    assert (saved_path / "manifest.json").exists()

    # Verify reloading
    loaded_X = np.load(saved_path / "X.npy")
    loaded_y_c = np.load(saved_path / "y_clean.npy")
    loaded_y_corr = np.load(saved_path / "y_corrupted.npy")
    loaded_mask = np.load(saved_path / "error_mask.npy")
    with open(saved_path / "manifest.json", "r", encoding="utf-8") as f:
        loaded_manifest = json.load(f)

    np.testing.assert_array_equal(loaded_X, X_bm)
    np.testing.assert_array_equal(loaded_y_c, y_c)
    np.testing.assert_array_equal(loaded_y_corr, y_corr)
    np.testing.assert_array_equal(loaded_mask, mask)
    assert loaded_manifest == manifest

    # Expect FileExistsError if overwrite=False
    with pytest.raises(FileExistsError):
        save_benchmark_artifacts(X_bm, y_c, y_corr, mask, manifest, output_dir, overwrite=False)

    # Overwrite=True should succeed
    save_benchmark_artifacts(X_bm, y_c, y_corr, mask, manifest, output_dir, overwrite=True)


def test_generate_dataset_benchmarks_helper(tmp_path):
    results = generate_dataset_benchmarks(
        dataset_name="wine",
        noise_rates=(0.05, 0.10, 0.20),
        seed=42,
        base_dir=tmp_path / "benchmarks",
        overwrite=True,
    )

    assert "0.05" in results
    assert "0.10" in results
    assert "0.20" in results

    assert (tmp_path / "benchmarks" / "wine" / "noise_05" / "seed_42" / "manifest.json").exists()
    assert (tmp_path / "benchmarks" / "wine" / "noise_10" / "seed_42" / "manifest.json").exists()
    assert (tmp_path / "benchmarks" / "wine" / "noise_20" / "seed_42" / "manifest.json").exists()


def test_validation_errors(clean_arrays):
    X, y = clean_arrays
    meta = {"dataset_name": "test"}

    # Non 2D X
    with pytest.raises(ValueError, match="2D numpy array"):
        create_corrupted_benchmark(X.ravel(), y, meta, 0.10, seed=42)

    # Non 1D y
    with pytest.raises(ValueError, match="1D numpy array"):
        create_corrupted_benchmark(X, y.reshape(-1, 1), meta, 0.10, seed=42)

    # Mismatched length
    with pytest.raises(ValueError, match="equal length"):
        create_corrupted_benchmark(X[:-1], y, meta, 0.10, seed=42)

    # Empty dataset
    with pytest.raises(ValueError, match="empty"):
        create_corrupted_benchmark(np.empty((0, 5)), np.empty((0,), dtype=int), meta, 0.10, seed=42)

    # Non integer y
    with pytest.raises(ValueError, match="integer dtype"):
        create_corrupted_benchmark(X, y.astype(float), meta, 0.10, seed=42)

    # Single class dataset
    with pytest.raises(ValueError, match="at least two classes"):
        create_corrupted_benchmark(X, np.zeros_like(y), meta, 0.10, seed=42)

    # Non contiguous labels (e.g. 0 and 2)
    y_non_contig = np.where(y == 1, 2, 0)
    with pytest.raises(ValueError, match="contiguous integers"):
        create_corrupted_benchmark(X, y_non_contig, meta, 0.10, seed=42)

    # Invalid noise rate (e.g. 0.15)
    with pytest.raises(ValueError, match="noise_rate must be exactly one of"):
        create_corrupted_benchmark(X, y, meta, 0.15, seed=42)

    # Invalid seed
    with pytest.raises(ValueError, match="valid integer"):
        create_corrupted_benchmark(X, y, meta, 0.10, seed="42")
