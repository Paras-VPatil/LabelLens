"""
Unit and integration tests for Signal C: Ensemble Disagreement (TASK-003 - Paras).
Tests hard prediction disagreement, pairwise Total Variation distance, and real dataset contracts.
"""

import pytest
import numpy as np

from labellens.config.schema import DisagreementConfig
from labellens.ingestion import DataLoader, ingest_dataset
from labellens.modeling import run_baseline
from labellens.signals.signal_c_ensemble import (
    EnsembleDisagreementSignal,
    compute_disagreement_signal,
)


def test_signal_c_mathematical_formulation():
    """Verify exact mathematical behaviors of C1, C2, and fused S_C."""
    all_model_oof = {
        "lr": np.array([
            [0.90, 0.10],  # Sample 0: all models agree on class 0 with similar probs
            [0.90, 0.10],  # Sample 1: large disagreement (LR=0, RF=1, XGB=0)
            [0.70, 0.30],  # Sample 2: identical probabilities
        ], dtype=np.float64),
        "rf": np.array([
            [0.85, 0.15],
            [0.10, 0.90],
            [0.70, 0.30],
        ], dtype=np.float64),
        "xgb": np.array([
            [0.88, 0.12],
            [0.55, 0.45],
            [0.70, 0.30],
        ], dtype=np.float64),
    }

    signal = EnsembleDisagreementSignal()
    components = signal.compute_components(all_model_oof)

    c1 = components["hard_disagreement"]
    c2 = components["pairwise_tv_distance"]
    sc = components["signal_c"]

    # 1. Sample 0: unanimous hard vote (class 0) -> C1 = 0
    assert np.isclose(c1[0], 0.0, atol=1e-5)
    assert c2[0] < 0.05  # Low probability distance
    assert sc[0] < 0.05

    # 2. Sample 1: 2 vote class 0, 1 votes class 1 -> max vote = 2 -> C1 = 1 - 2/3 = 1/3
    assert np.isclose(c1[1], 1.0 / 3.0, atol=1e-5)
    # Pairwise TV distances: LR-RF=0.8, LR-XGB=0.35, RF-XGB=0.45 -> mean = 1.6 / 3 ≈ 0.533
    assert np.isclose(c2[1], 1.6 / 3.0, atol=1e-3)
    assert sc[1] > sc[0]

    # 3. Sample 2: perfectly identical models -> C1 = 0, C2 = 0, S_C = 0
    assert np.isclose(c1[2], 0.0, atol=1e-5)
    assert np.isclose(c2[2], 0.0, atol=1e-5)
    assert np.isclose(sc[2], 0.0, atol=1e-5)


def test_signal_c_maximally_divergent_multiclass():
    """Verify 3-class completely divergent predictions."""
    all_model_oof = {
        "lr": np.array([[1.0, 0.0, 0.0]], dtype=np.float64),
        "rf": np.array([[0.0, 1.0, 0.0]], dtype=np.float64),
        "xgb": np.array([[0.0, 0.0, 1.0]], dtype=np.float64),
    }

    signal = EnsembleDisagreementSignal()
    components = signal.compute_components(all_model_oof)

    # Max vote is 1 out of 3 -> C1 = 1 - 1/3 = 2/3
    assert np.isclose(components["hard_disagreement"][0], 2.0 / 3.0, atol=1e-5)
    # Pairwise TV is exactly 1.0 for each pair -> C2 = 1.0
    assert np.isclose(components["pairwise_tv_distance"][0], 1.0, atol=1e-5)
    # Fused: 0.5 * (2/3) + 0.5 * 1.0 = 5/6 ≈ 0.8333
    assert np.isclose(components["signal_c"][0], 5.0 / 6.0, atol=1e-5)


def test_signal_c_weight_configurations():
    """Verify custom hard vs probability weight configs."""
    all_model_oof = {
        "lr": np.array([[0.51, 0.49]], dtype=np.float64),
        "rf": np.array([[0.51, 0.49]], dtype=np.float64),
        "xgb": np.array([[0.49, 0.51]], dtype=np.float64),
    }

    # Pure hard disagreement (2 agree, 1 disagrees -> C1 = 1/3)
    cfg_hard = DisagreementConfig(hard_weight=1.0, probability_weight=0.0)
    s_hard = compute_disagreement_signal(all_model_oof, config=cfg_hard)
    assert np.isclose(s_hard[0], 1.0 / 3.0, atol=1e-5)

    # Pure probability disagreement (very small probabilities difference ~ 0.02)
    cfg_prob = DisagreementConfig(hard_weight=0.0, probability_weight=1.0)
    s_prob = compute_disagreement_signal(all_model_oof, config=cfg_prob)
    assert s_prob[0] < 0.05


def test_signal_c_validation_and_errors():
    """Verify error checking on empty or shape-mismatched inputs."""
    signal = EnsembleDisagreementSignal()

    with pytest.raises(ValueError, match="empty"):
        signal.compute({})

    with pytest.raises(ValueError, match="Shape mismatch"):
        signal.compute({
            "lr": np.zeros((10, 2)),
            "rf": np.zeros((8, 2)),
        })


def test_signal_c_on_breast_cancer():
    """Integration test: compute Signal C on Breast Cancer baseline models."""
    loader = DataLoader()
    df = loader.load_builtin_dataset("breast_cancer")
    X_clean, y_clean, _ = ingest_dataset(df, target_column="target", dataset_name="breast_cancer")

    base_result = run_baseline(X_clean, y_clean)
    all_model_oof = base_result["all_model_oof"]

    s_c = compute_disagreement_signal(all_model_oof)

    assert isinstance(s_c, np.ndarray)
    assert s_c.shape == (569,)
    assert not np.isnan(s_c).any()
    assert not np.isinf(s_c).any()
    assert s_c.min() >= 0.0
    assert s_c.max() <= 1.0


def test_signal_c_on_wine():
    """Integration test: compute Signal C on Wine multiclass baseline models."""
    loader = DataLoader()
    df = loader.load_builtin_dataset("wine")
    X_clean, y_clean, _ = ingest_dataset(df, target_column="target", dataset_name="wine")

    base_result = run_baseline(X_clean, y_clean)
    all_model_oof = base_result["all_model_oof"]

    s_c = compute_disagreement_signal(all_model_oof)

    assert s_c.shape == (178,)
    assert not np.isnan(s_c).any()
    assert not np.isinf(s_c).any()
    assert s_c.min() >= 0.0
    assert s_c.max() <= 1.0


def test_signal_c_on_adult():
    """Integration test: compute Signal C on Adult Census baseline models (N=32561)."""
    loader = DataLoader()
    df = loader.load_builtin_dataset("adult")
    X_clean, y_clean, _ = ingest_dataset(df, target_column="income", dataset_name="adult")

    base_result = run_baseline(X_clean, y_clean)
    all_model_oof = base_result["all_model_oof"]

    s_c = compute_disagreement_signal(all_model_oof)

    assert s_c.shape == (32561,)
    assert not np.isnan(s_c).any()
    assert not np.isinf(s_c).any()
    assert s_c.min() >= 0.0
    assert s_c.max() <= 1.0
