"""
Tests for Data Ingestion, Profiling, and Preprocessing (Module 1 - Sarthak).
"""

from labellens.ingestion.loader import DataLoader
from labellens.ingestion.profiler import DataProfiler
from labellens.ingestion.preprocessor import DataPreprocessor


def test_profiler(sample_dataset):
    loader = DataLoader(target_column="target")
    X, y = loader.split_features_target(sample_dataset)

    profiler = DataProfiler()
    profile = profiler.profile(X, y)

    assert profile["n_samples"] == 200
    assert profile["n_features"] == 10
    assert profile["task_type"] == "binary"
    assert profile["num_classes"] == 2


def test_preprocessor(sample_dataset):
    loader = DataLoader(target_column="target")
    X, y = loader.split_features_target(sample_dataset)

    preprocessor = DataPreprocessor(scaling="standard")
    X_clean, y_clean = preprocessor.fit_transform(X, y)

    assert X_clean.shape == (200, 10)
    assert len(y_clean) == 200
