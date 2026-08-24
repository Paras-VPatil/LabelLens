"""
Tests for Data Ingestion, Profiling, and Preprocessing (Module 1 - Sarthak).
"""

import numpy as np
import pandas as pd
from labellens.ingestion import DataLoader, DataProfiler, DataPreprocessor, ingest_dataset


def test_profiler(sample_dataset):
    loader = DataLoader(target_column="target")
    X, y = loader.split_features_target(sample_dataset)

    profiler = DataProfiler()
    profile = profiler.profile(X, y)

    assert profile["n_samples"] == 200
    assert profile["n_features"] == 10
    assert profile["task_type"] == "binary"
    assert profile["num_classes"] == 2
    assert "n_duplicates" in profile


def test_preprocessor(sample_dataset):
    loader = DataLoader(target_column="target")
    X, y = loader.split_features_target(sample_dataset)

    preprocessor = DataPreprocessor(scaling="standard")
    X_clean, y_clean = preprocessor.fit_transform(X, y)

    assert isinstance(X_clean, np.ndarray)
    assert isinstance(y_clean, np.ndarray)
    assert X_clean.shape == (200, 10)
    assert len(y_clean) == 200
    assert preprocessor.is_fitted


def test_ingest_dataset_helper(sample_dataset):
    X_clean, y_clean, meta = ingest_dataset(sample_dataset, target_column="target", dataset_name="sample")

    assert X_clean.shape == (200, 10)
    assert y_clean.shape == (200,)
    assert meta["n_samples"] == 200
    assert meta["n_features"] == 10
    assert meta["scaling"] == "standard"
