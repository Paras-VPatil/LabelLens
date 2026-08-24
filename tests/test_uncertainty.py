"""
Unit and integration tests for Signal A: Model Uncertainty & Confidence (TASK-003 - Paras).
Tests mathematical formulations, sub-components, weight configurations, and real dataset contracts.
"""

import pytest
import numpy as np

from labellens.config.schema import UncertaintyConfig
from labellens.ingestion import DataLoader, ingest_dataset
from labellens.modeling import run_baseline
from labellens.signals.signal_a_uncertainty import (
    UncertaintySignal,
    compute_uncertainty_signal,
)
from labellens.signals.signal_utils import normalize_01, validate_signal_vector


def test_signal_a_mathematical_formulation():
    """Verify exact mathematical behaviors of A1, A2, A3, and fused S_A."""
    # Binary test cases with observed label = 0
    probs = np.array([
        [0.99, 0.01],  # Highly confident in observed label -> very low suspicion
        [0.50, 0.50],  # Maximum boundary ambiguity -> high uncertainty
        [0.01, 0.99],  # Highly confident in OPPOSITE label -> high suspicion
    ], dtype=np.float64)
    y = np.array([0, 0, 0], dtype=np.int64)

    signal = UncertaintySignal()
    components = signal.compute_components(probs, y)

    a1 = components["observed_label_uncertainty"]
    a2 = components["normalized_entropy"]
    a3 = components["margin_uncertainty"]
    sa = components["signal_a"]

    # 1. Observed-label uncertainty (A1 = 1 - P(obs))
    assert np.isclose(a1[0], 0.01, atol=1e-3)
    assert np.isclose(a1[1], 0.50, atol=1e-3)
    assert np.isclose(a1[2], 0.99, atol=1e-3)

    # 2. Normalized Shannon entropy (A2)
    # Binary 50/50 distribution has normalized entropy = 1.0
    assert np.isclose(a2[1], 1.0, atol=1e-3)
    assert a2[0] < 0.15
    assert a2[2] < 0.15

    # 3. Margin uncertainty (A3 = 1 - (p_top - p_second))
    # Margin for [0.99, 0.01] is 0.98 -> A3 = 0.02
    assert np.isclose(a3[0], 0.02, atol=1e-3)
    # Margin for [0.50, 0.50] is 0.00 -> A3 = 1.00
    assert np.isclose(a3[1], 1.00, atol=1e-3)
    assert np.isclose(a3[2], 0.02, atol=1e-3)

    # 4. Fused Signal A: S_A[0] should be strictly lower than both S_A[1] and S_A[2]
    assert sa[0] < sa[1]
    assert sa[0] < sa[2]
    assert np.all(sa >= 0.0) and np.all(sa <= 1.0)


def test_signal_a_multiclass_entropy():
    """Verify multiclass Shannon entropy normalization on 3-class distribution."""
    # Multiclass (C=3): perfectly uniform [1/3, 1/3, 1/3]
    probs = np.array([[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]], dtype=np.float64)
    y = np.array([1], dtype=np.int64)

    signal = UncertaintySignal()
    components = signal.compute_components(probs, y)

    # Entropy should be exactly 1.0 for uniform distribution
    assert np.isclose(components["normalized_entropy"][0], 1.0, atol=1e-5)
    # Margin is 0.0 -> margin uncertainty = 1.0
    assert np.isclose(components["margin_uncertainty"][0], 1.0, atol=1e-5)
    # Observed label uncertainty is 1 - 1/3 = 2/3
    assert np.isclose(components["observed_label_uncertainty"][0], 2.0 / 3.0, atol=1e-5)


def test_signal_a_configurable_weights():
    """Verify that custom weight configurations are respected."""
    probs = np.array([[0.8, 0.2], [0.4, 0.6]], dtype=np.float64)
    y = np.array([0, 0], dtype=np.int64)

    # Weight purely on observed label uncertainty
    cfg_obs = UncertaintyConfig(observed_label_weight=1.0, entropy_weight=0.0, margin_weight=0.0)
    s_obs = compute_uncertainty_signal(probs, y, config=cfg_obs)
    assert np.allclose(s_obs, [0.2, 0.6], atol=1e-5)

    # Weight purely on margin uncertainty
    cfg_margin = UncertaintyConfig(observed_label_weight=0.0, entropy_weight=0.0, margin_weight=1.0)
    s_margin = compute_uncertainty_signal(probs, y, config=cfg_margin)
    # Margins are (0.8 - 0.2 = 0.6 -> 0.4) and (0.6 - 0.4 = 0.2 -> 0.8)
    assert np.allclose(s_margin, [0.4, 0.8], atol=1e-5)


def test_signal_a_validation_and_errors():
    """Test input validation for shape mismatch and invalid types."""
    signal = UncertaintySignal()

    # Mismatched rows
    probs = np.zeros((10, 2))
    y = np.zeros(8, dtype=np.int64)
    with pytest.raises(ValueError, match="Dimension mismatch"):
        signal.compute(probs, y)

    # Invalid dimension
    with pytest.raises(ValueError, match="Expected 2D numpy array"):
        signal.compute(np.zeros(10), np.zeros(10))


def test_signal_a_on_breast_cancer():
    """Integration test: compute Signal A on Breast Cancer OOF probabilities."""
    loader = DataLoader()
    df = loader.load_builtin_dataset("breast_cancer")
    X_clean, y_clean, _ = ingest_dataset(df, target_column="target", dataset_name="breast_cancer")

    base_result = run_baseline(X_clean, y_clean)
    oof_probs = base_result["oof_probs"]

    s_a = compute_uncertainty_signal(oof_probs, y_clean)

    assert isinstance(s_a, np.ndarray)
    assert s_a.shape == (569,)
    assert not np.isnan(s_a).any()
    assert not np.isinf(s_a).any()
    assert s_a.min() >= 0.0
    assert s_a.max() <= 1.0


def test_signal_a_on_wine():
    """Integration test: compute Signal A on Wine OOF probabilities (multiclass C=3)."""
    loader = DataLoader()
    df = loader.load_builtin_dataset("wine")
    X_clean, y_clean, _ = ingest_dataset(df, target_column="target", dataset_name="wine")

    base_result = run_baseline(X_clean, y_clean)
    oof_probs = base_result["oof_probs"]

    s_a = compute_uncertainty_signal(oof_probs, y_clean)

    assert s_a.shape == (178,)
    assert not np.isnan(s_a).any()
    assert not np.isinf(s_a).any()
    assert s_a.min() >= 0.0
    assert s_a.max() <= 1.0


def test_signal_a_on_adult():
    """Integration test: compute Signal A on Adult Census OOF probabilities (N=32561)."""
    loader = DataLoader()
    df = loader.load_builtin_dataset("adult")
    X_clean, y_clean, _ = ingest_dataset(df, target_column="income", dataset_name="adult")

    base_result = run_baseline(X_clean, y_clean)
    oof_probs = base_result["oof_probs"]

    s_a = compute_uncertainty_signal(oof_probs, y_clean)

    assert s_a.shape == (32561,)
    assert not np.isnan(s_a).any()
    assert not np.isinf(s_a).any()
    assert s_a.min() >= 0.0
    assert s_a.max() <= 1.0
