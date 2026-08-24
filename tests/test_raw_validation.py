"""
Raw dataset ingestion and frozen contract validation tests (TASK-001 - Sarthak).
Validates Breast Cancer, Wine, and Adult Income datasets without modification.
"""

import numpy as np
from sklearn.datasets import load_breast_cancer, load_wine
from labellens.ingestion import DataLoader, DataProfiler, DataPreprocessor, ingest_dataset


def test_breast_cancer_raw_vs_processed():
    # 1. Load sklearn reference raw data
    cancer_ref = load_breast_cancer()
    X_ref, y_ref = cancer_ref.data, cancer_ref.target

    # 2. Load via DataLoader
    loader = DataLoader()
    df = loader.load_builtin_dataset("breast_cancer")
    X_raw, y_raw = loader.split_features_target(df, "target")

    # 3. Assert RAW values match sklearn reference exactly
    np.testing.assert_array_equal(X_raw.values, X_ref)
    np.testing.assert_array_equal(y_raw.values, y_ref)
    assert X_raw.values.dtype == np.float64
    assert y_raw.values.dtype == np.int64

    # 4. Ingest and check processed contract
    X_clean, y_clean, meta = ingest_dataset(df, target_column="target", dataset_name="breast_cancer")

    assert isinstance(X_clean, np.ndarray)
    assert isinstance(y_clean, np.ndarray)
    assert X_clean.shape == (569, 30)
    assert y_clean.shape == (569,)
    assert meta["num_classes"] == 2
    assert meta["task_type"] == "binary"
    assert meta["total_missing_cells"] == 0
    assert meta["n_duplicates"] == 0

    # 5. Check 0 NaN and 0 Inf
    assert np.isnan(X_clean).sum() == 0
    assert np.isinf(X_clean).sum() == 0


def test_wine_raw_vs_processed():
    # 1. Load sklearn reference raw data
    wine_ref = load_wine()
    X_ref, y_ref = wine_ref.data, wine_ref.target

    # 2. Load via DataLoader
    loader = DataLoader()
    df = loader.load_builtin_dataset("wine")
    X_raw, y_raw = loader.split_features_target(df, "target")

    # 3. Assert RAW values match sklearn reference exactly
    np.testing.assert_array_equal(X_raw.values, X_ref)
    np.testing.assert_array_equal(y_raw.values, y_ref)
    assert X_raw.values.dtype == np.float64
    assert y_raw.values.dtype == np.int64

    # 4. Ingest and check processed contract
    X_clean, y_clean, meta = ingest_dataset(df, target_column="target", dataset_name="wine")

    assert isinstance(X_clean, np.ndarray)
    assert isinstance(y_clean, np.ndarray)
    assert X_clean.shape == (178, 13)
    assert y_clean.shape == (178,)
    assert meta["num_classes"] == 3
    assert meta["task_type"] == "multiclass"
    assert meta["total_missing_cells"] == 0

    # 5. Check 0 NaN and 0 Inf
    assert np.isnan(X_clean).sum() == 0
    assert np.isinf(X_clean).sum() == 0


def test_adult_raw_vs_processed():
    loader = DataLoader()
    df = loader.load_builtin_dataset("adult")
    X_raw, y_raw = loader.split_features_target(df, "income")

    # 1. Profiler detects missing cells in raw data
    profiler = DataProfiler()
    profile = profiler.profile(X_raw, y_raw, dataset_name="adult")
    assert profile["total_missing_cells"] == 4262

    # 2. Ingest & preprocess
    X_clean, y_clean, meta = ingest_dataset(df, target_column="income", dataset_name="adult")

    assert isinstance(X_clean, np.ndarray)
    assert isinstance(y_clean, np.ndarray)
    assert X_clean.shape[0] == 32561
    assert X_clean.shape[1] == 105
    assert y_clean.shape == (32561,)
    assert meta["num_classes"] == 2
    assert meta["task_type"] == "binary"
    assert meta["total_missing_cells"] == 4262

    # 3. Assert missing values are fully imputed: 0 NaN, 0 Inf
    assert np.isnan(X_clean).sum() == 0
    assert np.isinf(X_clean).sum() == 0
    assert np.isnan(y_clean).sum() == 0
