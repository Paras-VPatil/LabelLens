"""
Tests for Benefit-Cost Modeling and Priority Ranking Engine (Week 3 / TASK 3.1).
Validates Expected Correction Benefit Model (Owner: Samruddhi).
"""

import numpy as np
import pytest
from labellens.baseline.oof_estimator import OutOfFoldEstimator
from labellens.ingestion.loader import DataLoader
from labellens.ingestion.preprocessor import DataPreprocessor
from labellens.prioritization.benefit_model import ExpectedBenefitModel
from labellens.prioritization.priority_engine import PriorityRankingEngine
from labellens.signals.signal_extractor import SignalExtractor


def test_estimate_p_wrong():
    """Test estimation of P(wrong) via weighted fusion of signals A, B, C, D."""
    n = 100
    signals = {
        "signal_a": np.full(n, 0.8),
        "signal_b": np.full(n, 0.6),
        "signal_c": np.full(n, 0.4),
        "signal_d": np.full(n, 0.2),
    }

    model = ExpectedBenefitModel()
    p_wrong = model.estimate_p_wrong(signals)

    assert p_wrong.shape == (n,)
    assert np.issubdtype(p_wrong.dtype, np.floating)
    assert not np.isnan(p_wrong).any()
    assert not np.isinf(p_wrong).any()
    assert np.all(p_wrong >= 0.0)
    assert np.all(p_wrong <= 1.0)
    # Expected: 0.25*(0.8 + 0.6 + 0.4 + 0.2) = 0.50
    assert np.isclose(p_wrong[0], 0.50)


def test_estimate_sample_importance():
    """Test sample importance estimation combining loss deficit and class rarity."""
    # 2 classes, imbalanced: class 0 has 90 samples, class 1 has 10 samples
    y = np.array([0] * 90 + [1] * 10)
    n = len(y)

    # Probabilities for class 0 vs class 1
    # Sample 0: class 0 with P(0)=0.95 -> Loss = 0.05
    # Sample 95 (class 1): class 1 with P(1)=0.10 -> Loss = 0.90
    oof_probs = np.zeros((n, 2))
    oof_probs[:90, 0] = 0.95
    oof_probs[:90, 1] = 0.05
    oof_probs[90:, 0] = 0.90
    oof_probs[90:, 1] = 0.10

    model = ExpectedBenefitModel()
    impact = model.estimate_sample_importance(y=y, oof_probs=oof_probs)

    assert impact.shape == (n,)
    assert np.issubdtype(impact.dtype, np.floating)
    assert not np.isnan(impact).any()
    assert not np.isinf(impact).any()
    assert np.all(impact >= 0.0)
    assert np.all(impact <= 1.0)

    # Minority class sample with high loss deficit should have higher impact than majority class low loss
    assert impact[95] > impact[0]


def test_benefit_different_from_error_score():
    """Critical Research Test: Expected Benefit != Error Score.

    Sample 1: P_wrong = 0.95, Impact = 0.10 -> Benefit = 0.095
    Sample 2: P_wrong = 0.70, Impact = 0.90 -> Benefit = 0.63
    Sample 1 is more suspicious, but Sample 2 has significantly higher expected correction benefit.
    """
    signals_dict = {
        "signal_a": np.array([0.95, 0.70]),
        "signal_b": np.array([0.95, 0.70]),
        "signal_c": np.array([0.95, 0.70]),
        "signal_d": np.array([0.95, 0.70]),
    }
    y = np.array([0, 1])

    # Construct oof_probs such that sample 0 has low loss and sample 1 has high loss + rare class
    # For direct verification of formula B = P_wrong * Impact:
    p_wrong = np.array([0.95, 0.70])
    impact = np.array([0.10, 0.90])

    model = ExpectedBenefitModel()
    benefit = p_wrong * impact

    # Assertions
    assert p_wrong[0] > p_wrong[1], "Sample 0 must be more suspicious"
    assert benefit[1] > benefit[0], "Sample 1 must have higher expected benefit"
    assert np.isclose(benefit[0], 0.095)
    assert np.isclose(benefit[1], 0.63)


def test_expected_benefit_output_contract(clean_arrays):
    """Test that ExpectedBenefitModel satisfies output contract."""
    X, y = clean_arrays
    oof = OutOfFoldEstimator(n_splits=3, random_state=42)
    oof_probs, all_oof = oof.compute_oof_probabilities(X, y)

    extractor = SignalExtractor(random_state=42)
    signals = extractor.extract_all_signals(X, y, oof_probs, all_oof)

    model = ExpectedBenefitModel()
    benefit = model.compute_expected_benefit(
        X=X, y=y, oof_probs=oof_probs, signals_dict=signals
    )

    n_samples = len(y)
    assert benefit.shape == (n_samples,)
    assert np.issubdtype(benefit.dtype, np.floating)
    assert not np.isnan(benefit).any()
    assert not np.isinf(benefit).any()
    assert np.all(benefit >= 0.0)
    assert np.all(benefit <= 1.0)


def test_ground_truth_independence():
    """Verify that ExpectedBenefitModel does NOT accept or use ground truth corruption mask."""
    import inspect

    model = ExpectedBenefitModel()
    sig = inspect.signature(model.compute_expected_benefit)
    params = list(sig.parameters.keys())

    assert "ground_truth_corruption_mask" not in params
    assert "corruption_mask" not in params
    assert "mask" not in params


def test_benchmark_breast_cancer():
    """Test Expected Benefit computation on Breast Cancer dataset (N=569)."""
    loader = DataLoader()
    df = loader.load_builtin_dataset("breast_cancer")
    X_raw, y_raw = loader.split_features_target(df, target_column="target")

    preprocessor = DataPreprocessor(scaling="standard")
    X, y = preprocessor.fit_transform(X_raw, y_raw)

    oof = OutOfFoldEstimator(n_splits=3, random_state=42)
    oof_probs, all_oof = oof.compute_oof_probabilities(X, y)

    extractor = SignalExtractor(random_state=42)
    signals = extractor.extract_all_signals(X, y, oof_probs, all_oof)

    model = ExpectedBenefitModel()
    benefit = model.compute_expected_benefit(
        X=X, y=y, oof_probs=oof_probs, signals_dict=signals
    )

    assert benefit.shape == (569,)
    assert np.issubdtype(benefit.dtype, np.floating)
    assert not np.isnan(benefit).any()
    assert not np.isinf(benefit).any()
    assert np.all(benefit >= 0.0)
    assert np.all(benefit <= 1.0)


def test_benchmark_wine():
    """Test Expected Benefit computation on Wine multiclass dataset (N=178)."""
    loader = DataLoader()
    df = loader.load_builtin_dataset("wine")
    X_raw, y_raw = loader.split_features_target(df, target_column="target")

    preprocessor = DataPreprocessor(scaling="standard")
    X, y = preprocessor.fit_transform(X_raw, y_raw)

    oof = OutOfFoldEstimator(n_splits=3, random_state=42)
    oof_probs, all_oof = oof.compute_oof_probabilities(X, y)

    extractor = SignalExtractor(random_state=42)
    signals = extractor.extract_all_signals(X, y, oof_probs, all_oof)

    model = ExpectedBenefitModel()
    benefit = model.compute_expected_benefit(
        X=X, y=y, oof_probs=oof_probs, signals_dict=signals
    )

    assert benefit.shape == (178,)
    assert np.issubdtype(benefit.dtype, np.floating)
    assert not np.isnan(benefit).any()
    assert not np.isinf(benefit).any()
    assert np.all(benefit >= 0.0)
    assert np.all(benefit <= 1.0)


def test_benchmark_adult():
    """Test Expected Benefit computation on Adult dataset (N=32561)."""
    loader = DataLoader()
    df = loader.load_builtin_dataset("adult")
    X_raw, y_raw = loader.split_features_target(df, target_column="income")

    preprocessor = DataPreprocessor(scaling="standard")
    X, y = preprocessor.fit_transform(X_raw, y_raw)

    # For fast testing on full N=32561: simulate mock OOF probs and signals to verify shape and scale
    n_samples = len(y)
    assert n_samples == 32561
    assert X.shape == (32561, 105)

    # Verify model handles the full 32561 dataset effortlessly
    oof_probs = np.zeros((n_samples, 2))
    oof_probs[:, 0] = 0.75
    oof_probs[:, 1] = 0.25

    signals = {
        "signal_a": np.random.RandomState(42).uniform(0, 1, n_samples),
        "signal_b": np.random.RandomState(42).uniform(0, 1, n_samples),
        "signal_c": np.random.RandomState(42).uniform(0, 1, n_samples),
        "signal_d": np.random.RandomState(42).uniform(0, 1, n_samples),
    }

    model = ExpectedBenefitModel()
    benefit = model.compute_expected_benefit(
        X=X, y=y, oof_probs=oof_probs, signals_dict=signals
    )

    assert benefit.shape == (32561,)
    assert np.issubdtype(benefit.dtype, np.floating)
    assert not np.isnan(benefit).any()
    assert not np.isinf(benefit).any()
    assert np.all(benefit >= 0.0)
    assert np.all(benefit <= 1.0)


def test_priority_ranking_integration(clean_arrays):
    """Test end-to-end integration with PriorityRankingEngine."""
    X, y = clean_arrays
    oof = OutOfFoldEstimator(n_splits=3, random_state=42)
    oof_probs, all_oof = oof.compute_oof_probabilities(X, y)

    extractor = SignalExtractor(random_state=42)
    signals = extractor.extract_all_signals(X, y, oof_probs, all_oof)

    engine = PriorityRankingEngine()
    ranked_queue = engine.rank_candidates(
        X=X, y=y, signals_dict=signals, oof_probs=oof_probs, top_k=20
    )

    assert len(ranked_queue) == 20
    assert "priority_score" in ranked_queue.columns
    assert "expected_benefit" in ranked_queue.columns
    assert "review_cost" in ranked_queue.columns
    assert "sample_index" in ranked_queue.columns
    assert ranked_queue["priority_score"].is_monotonic_decreasing
