"""
Pytest configuration and test fixtures for LabelLens test suite.
"""

import pytest
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification


@pytest.fixture
def sample_dataset():
    """Generates synthetic tabular classification dataset for testing."""
    X, y = make_classification(
        n_samples=200,
        n_features=10,
        n_informative=6,
        n_classes=2,
        random_state=42,
    )
    feature_cols = [f"feat_{i}" for i in range(10)]
    df = pd.DataFrame(X, columns=feature_cols)
    df["target"] = y
    return df


@pytest.fixture
def clean_arrays(sample_dataset):
    X = sample_dataset.drop(columns=["target"]).values
    y = sample_dataset["target"].values
    return X, y
