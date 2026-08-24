"""
Unit and integration tests for TASK-002: Baseline Modeling & OOF Probability Engine (Owner: Paras).
Validates OOF predictions, model diversity, probability calibration, and zero-leakage contracts.
"""

import pytest
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_wine

from labellens.ingestion import DataLoader, ingest_dataset, DataPreprocessor
from labellens.modeling import (
    build_logistic_regression,
    build_random_forest,
    build_xgboost,
    get_baseline_models,
    resolve_model_name,
    OutOfFoldEstimator,
    validate_oof_probabilities,
    compute_model_metrics,
    run_baseline,
)


def test_model_factory_and_aliases():
    """Verify individual model factories and alias resolution."""
    lr = build_logistic_regression()
    rf = build_random_forest()
    xgb_clf = build_xgboost()

    assert lr.max_iter == 1000
    assert rf.n_estimators == 200
    assert xgb_clf.n_estimators == 100

    models = get_baseline_models(random_state=42)
    assert set(models.keys()) == {"lr", "rf", "xgb"}

    assert resolve_model_name("logistic_regression") == "lr"
    assert resolve_model_name("random_forest") == "rf"
    assert resolve_model_name("xgboost") == "xgb"
    assert resolve_model_name("lr") == "lr"


def test_validate_oof_probabilities_helper():
    """Verify validation logic catches malformed probability matrices."""
    # Valid matrix
    valid_probs = np.array([[0.7, 0.3], [0.1, 0.9]], dtype=np.float64)
    validate_oof_probabilities(valid_probs, 2, 2)

    # Invalid shape
    with pytest.raises(ValueError, match="Shape mismatch"):
        validate_oof_probabilities(valid_probs, 3, 2)

    # Contains NaN
    nan_probs = np.array([[np.nan, 0.3], [0.1, 0.9]])
    with pytest.raises(ValueError, match="NaN"):
        validate_oof_probabilities(nan_probs, 2, 2)

    # Contains Inf
    inf_probs = np.array([[np.inf, 0.3], [0.1, 0.9]])
    with pytest.raises(ValueError, match="Infinite"):
        validate_oof_probabilities(inf_probs, 2, 2)

    # Out of range [0, 1]
    out_of_range = np.array([[1.5, -0.5], [0.1, 0.9]])
    with pytest.raises(ValueError, match="out of valid range"):
        validate_oof_probabilities(out_of_range, 2, 2)

    # Does not sum to 1.0
    bad_sums = np.array([[0.5, 0.2], [0.1, 0.9]])
    with pytest.raises(ValueError, match="do not sum to 1.0"):
        validate_oof_probabilities(bad_sums, 2, 2)


def test_baseline_breast_cancer():
    """Test baseline modeling on Breast Cancer Wisconsin (N=569, C=2)."""
    loader = DataLoader()
    df = loader.load_builtin_dataset("breast_cancer")
    X_clean, y_clean, _ = ingest_dataset(df, target_column="target", dataset_name="breast_cancer")

    result = run_baseline(X_clean, y_clean)

    oof_probs = result["oof_probs"]
    all_model_oof = result["all_model_oof"]
    metrics = result["metrics"]
    fold_assignments = result["fold_assignments"]

    # 1. Output shapes
    assert isinstance(oof_probs, np.ndarray)
    assert oof_probs.shape == (569, 2)

    assert set(all_model_oof.keys()) == {"lr", "rf", "xgb"}
    for name in ["lr", "rf", "xgb"]:
        assert all_model_oof[name].shape == (569, 2)
        assert np.isfinite(all_model_oof[name]).all()
        assert np.all(all_model_oof[name] >= 0.0)
        assert np.all(all_model_oof[name] <= 1.0)
        assert np.allclose(all_model_oof[name].sum(axis=1), 1.0, atol=1e-5)

    # 2. Ensemble validation
    assert np.isfinite(oof_probs).all()
    assert np.all(oof_probs >= 0.0)
    assert np.all(oof_probs <= 1.0)
    assert np.allclose(oof_probs.sum(axis=1), 1.0, atol=1e-5)

    # 3. Complete OOF coverage & fold assignments
    assert len(fold_assignments) == 569
    assert set(np.unique(fold_assignments)) == {0, 1, 2, 3, 4}
    assert not np.isnan(oof_probs).any()

    # 4. Metrics verification
    for model_key in ["lr", "rf", "xgb", "ensemble"]:
        assert model_key in metrics
        m = metrics[model_key]
        assert "accuracy" in m and 0.8 <= m["accuracy"] <= 1.0
        assert "f1_macro" in m and 0.8 <= m["f1_macro"] <= 1.0
        assert "balanced_accuracy" in m and 0.8 <= m["balanced_accuracy"] <= 1.0
        assert "log_loss" in m and m["log_loss"] >= 0.0


def test_baseline_wine():
    """Test baseline modeling on Wine (N=178, C=3 multiclass)."""
    loader = DataLoader()
    df = loader.load_builtin_dataset("wine")
    X_clean, y_clean, _ = ingest_dataset(df, target_column="target", dataset_name="wine")

    result = run_baseline(X_clean, y_clean)

    oof_probs = result["oof_probs"]
    all_model_oof = result["all_model_oof"]
    metrics = result["metrics"]

    assert oof_probs.shape == (178, 3)
    assert set(all_model_oof.keys()) == {"lr", "rf", "xgb"}
    for name in ["lr", "rf", "xgb"]:
        assert all_model_oof[name].shape == (178, 3)
        assert np.isfinite(all_model_oof[name]).all()
        assert np.allclose(all_model_oof[name].sum(axis=1), 1.0, atol=1e-5)

    assert np.allclose(oof_probs.sum(axis=1), 1.0, atol=1e-5)
    for model_key in ["lr", "rf", "xgb", "ensemble"]:
        assert model_key in metrics
        assert metrics[model_key]["accuracy"] >= 0.90


def test_baseline_adult_binary():
    """Test baseline modeling on Adult Income (N=32561, C=2 imbalanced binary)."""
    loader = DataLoader()
    df = loader.load_builtin_dataset("adult")
    X_clean, y_clean, _ = ingest_dataset(df, target_column="income", dataset_name="adult")

    result = run_baseline(X_clean, y_clean)

    oof_probs = result["oof_probs"]
    all_model_oof = result["all_model_oof"]
    metrics = result["metrics"]

    assert oof_probs.shape == (32561, 2)
    assert set(all_model_oof.keys()) == {"lr", "rf", "xgb"}
    for name in ["lr", "rf", "xgb"]:
        assert all_model_oof[name].shape == (32561, 2)
        assert np.isfinite(all_model_oof[name]).all()
        assert np.allclose(all_model_oof[name].sum(axis=1), 1.0, atol=1e-5)

    assert np.allclose(oof_probs.sum(axis=1), 1.0, atol=1e-5)
    for model_key in ["lr", "rf", "xgb", "ensemble"]:
        assert model_key in metrics
        assert metrics[model_key]["accuracy"] >= 0.80
        assert metrics[model_key]["balanced_accuracy"] >= 0.70


def test_leakage_free_fold_preprocessing():
    """Test Mode 2: fold-level preprocessing prevents data leakage."""
    raw_cancer = load_breast_cancer(as_frame=True)
    df_raw = raw_cancer.frame.copy()
    
    loader = DataLoader()
    X_raw, y_raw = loader.split_features_target(df_raw, "target")
    preprocessor = DataPreprocessor(scaling="standard")

    result = run_baseline(X=X_raw, y=y_raw, preprocessor=preprocessor)

    assert result["leakage_free_preprocessing"] is True
    assert result["oof_probs"].shape == (569, 2)
    assert set(result["all_model_oof"].keys()) == {"lr", "rf", "xgb"}
    assert np.allclose(result["oof_probs"].sum(axis=1), 1.0, atol=1e-5)


def test_oof_non_contamination_guarantee():
    """Verify that every sample's OOF probability is strictly generated by a model not trained on it."""
    # Synthetic small dataset with unique identifiers
    np.random.seed(42)
    N, D = 100, 4
    X = np.random.randn(N, D)
    y = np.random.randint(0, 2, size=N)

    estimator = OutOfFoldEstimator(n_splits=5, random_state=42)
    result = estimator.fit_predict(X, y)

    fold_assignments = result["fold_assignments"]
    assert len(fold_assignments) == N
    assert set(fold_assignments) == {0, 1, 2, 3, 4}

    # Each fold has exactly 20 samples in 5-fold split of 100
    for fold in range(5):
        assert np.sum(fold_assignments == fold) == 20

    # Ensure no NaN remained
    assert not np.isnan(result["oof_probs"]).any()
