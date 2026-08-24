"""
Tests for Score Fusion & Priority Ranking (TASK 3.3).
Validates Step 1 through Step 8 of Task 3.3 specification.
"""

import numpy as np
import pandas as pd
import pytest
from labellens.prioritization.priority_engine import (
    PriorityRankingEngine,
    fuse_scores,
    calculate_priority,
)


# ==============================================================================
# Step 8 Mandated Tests
# ==============================================================================

def test_1_correct_shapes():
    """Test 1 — Correct shapes: N signals -> N output rows."""
    n = 50
    sig_a = np.random.uniform(0, 1, n)
    sig_b = np.random.uniform(0, 1, n)
    sig_c = np.random.uniform(0, 1, n)
    sig_d = np.random.uniform(0, 1, n)
    benefit = np.random.uniform(0.1, 1.0, n)
    cost = np.random.uniform(0.1, 1.0, n)

    engine = PriorityRankingEngine()
    df_rank = engine.rank(
        signal_a=sig_a,
        signal_b=sig_b,
        signal_c=sig_c,
        signal_d=sig_d,
        expected_benefit=benefit,
        review_cost=cost,
    )

    assert len(df_rank) == n
    assert df_rank.shape[0] == n


def test_2_no_nan():
    """Test 2 — No NaN: assert not np.isnan(priority).any()."""
    n = 100
    sig_a = np.random.uniform(0, 1, n)
    sig_b = np.random.uniform(0, 1, n)
    sig_c = np.random.uniform(0, 1, n)
    sig_d = np.random.uniform(0, 1, n)
    benefit = np.random.uniform(0.0, 1.0, n)
    cost = np.random.uniform(0.0, 2.0, n)

    engine = PriorityRankingEngine()
    df_rank = engine.rank(
        signal_a=sig_a,
        signal_b=sig_b,
        signal_c=sig_c,
        signal_d=sig_d,
        expected_benefit=benefit,
        review_cost=cost,
    )

    priority = df_rank["priority_score"].to_numpy()
    assert not np.isnan(priority).any()
    assert not df_rank.isna().any().any()


def test_3_no_infinity():
    """Test 3 — No infinity: assert not np.isinf(priority).any()."""
    n = 100
    sig_a = np.random.uniform(0, 1, n)
    sig_b = np.random.uniform(0, 1, n)
    sig_c = np.random.uniform(0, 1, n)
    sig_d = np.random.uniform(0, 1, n)
    benefit = np.random.uniform(0.0, 1.0, n)
    cost = np.random.uniform(0.0, 2.0, n)

    engine = PriorityRankingEngine()
    df_rank = engine.rank(
        signal_a=sig_a,
        signal_b=sig_b,
        signal_c=sig_c,
        signal_d=sig_d,
        expected_benefit=benefit,
        review_cost=cost,
    )

    priority = df_rank["priority_score"].to_numpy()
    assert not np.isinf(priority).any()


def test_4_cost_protection():
    """Test 4 — Cost protection: cost = 0 should not cause division-by-zero."""
    sig_a = np.array([0.5, 0.8])
    sig_b = np.array([0.5, 0.8])
    sig_c = np.array([0.5, 0.8])
    sig_d = np.array([0.5, 0.8])
    benefit = np.array([0.9, 0.4])
    cost = np.array([0.0, 0.0])  # Zero cost

    engine = PriorityRankingEngine(epsilon=1e-8)
    df_rank = engine.rank(
        signal_a=sig_a,
        signal_b=sig_b,
        signal_c=sig_c,
        signal_d=sig_d,
        expected_benefit=benefit,
        review_cost=cost,
    )

    priority = df_rank["priority_score"].to_numpy()
    assert not np.isinf(priority).any()
    assert not np.isnan(priority).any()
    assert np.all(priority > 0)
    # Expected: 0.9 / 1e-8 = 9e7, 0.4 / 1e-8 = 4e7
    assert np.isclose(priority[0], 0.9 / 1e-8)
    assert np.isclose(priority[1], 0.4 / 1e-8)


def test_5_ranking_order():
    """Test 5 — Ranking:
    If benefit = [0.9, 0.5], cost = [0.1, 0.5], then priority[0] = 9, priority[1] = 1,
    so sample 0 must rank first.
    """
    sig_a = np.array([0.5, 0.5])
    sig_b = np.array([0.5, 0.5])
    sig_c = np.array([0.5, 0.5])
    sig_d = np.array([0.5, 0.5])
    benefit = np.array([0.9, 0.5])
    cost = np.array([0.1, 0.5])
    sample_index = np.array([0, 1])

    # Note: with epsilon=0 or small epsilon (e.g., 0.0), priority is exactly 9.0 and 1.0
    engine = PriorityRankingEngine(epsilon=0.0)
    df_rank = engine.rank(
        signal_a=sig_a,
        signal_b=sig_b,
        signal_c=sig_c,
        signal_d=sig_d,
        expected_benefit=benefit,
        review_cost=cost,
        sample_index=sample_index,
    )

    # Sample 0 must rank first (Rank 1)
    assert df_rank.iloc[0]["sample_index"] == 0
    assert np.isclose(df_rank.iloc[0]["priority_score"], 9.0)
    assert df_rank.iloc[1]["sample_index"] == 1
    assert np.isclose(df_rank.iloc[1]["priority_score"], 1.0)
    assert df_rank.iloc[0]["rank"] == 1
    assert df_rank.iloc[1]["rank"] == 2


def test_6_top_k():
    """Test 6 — Top-K: N = 100, K = 10 must return exactly 10 rows."""
    n = 100
    k = 10
    sig_a = np.random.uniform(0, 1, n)
    sig_b = np.random.uniform(0, 1, n)
    sig_c = np.random.uniform(0, 1, n)
    sig_d = np.random.uniform(0, 1, n)
    benefit = np.random.uniform(0.1, 1.0, n)
    cost = np.random.uniform(0.1, 1.0, n)

    engine = PriorityRankingEngine()
    df_top_k = engine.rank(
        signal_a=sig_a,
        signal_b=sig_b,
        signal_c=sig_c,
        signal_d=sig_d,
        expected_benefit=benefit,
        review_cost=cost,
        top_k=k,
    )

    assert len(df_top_k) == 10
    assert df_top_k["priority_score"].is_monotonic_decreasing


# ==============================================================================
# Additional Comprehensive Tests (Validation, Fusion, Configuration)
# ==============================================================================

def test_step_4_example_numerical_correctness():
    """Test Step 4 example from prompt:
    Sample 1: Benefit 0.90, Cost 0.30 -> Priority 3.00
    Sample 2: Benefit 0.70, Cost 0.20 -> Priority 3.50
    Sample 3: Benefit 0.95, Cost 0.80 -> Priority 1.19
    Sample 2 gets higher priority than sample 1.
    """
    benefit = np.array([0.90, 0.70, 0.95])
    cost = np.array([0.30, 0.20, 0.80])
    indices = np.array([1, 2, 3])

    sig = np.array([0.5, 0.5, 0.5])
    engine = PriorityRankingEngine(epsilon=0.0)
    df_rank = engine.rank(
        signal_a=sig,
        signal_b=sig,
        signal_c=sig,
        signal_d=sig,
        expected_benefit=benefit,
        review_cost=cost,
        sample_index=indices,
    )

    # Ranking order should be: Sample 2 (3.50), Sample 1 (3.00), Sample 3 (1.1875)
    assert df_rank.iloc[0]["sample_index"] == 2
    assert np.isclose(df_rank.iloc[0]["priority_score"], 3.50)
    assert df_rank.iloc[1]["sample_index"] == 1
    assert np.isclose(df_rank.iloc[1]["priority_score"], 3.00)
    assert df_rank.iloc[2]["sample_index"] == 3
    assert np.isclose(df_rank.iloc[2]["priority_score"], 0.95 / 0.80)


def test_step_7_output_columns():
    """Test that final DataFrame contains all required columns:
    sample_index, observed_label, error_score, expected_benefit, review_cost,
    priority_score, signal_a, signal_b, signal_c, signal_d.
    """
    n = 5
    sig_a = np.full(n, 0.9)
    sig_b = np.full(n, 0.8)
    sig_c = np.full(n, 0.7)
    sig_d = np.full(n, 0.6)
    benefit = np.full(n, 0.85)
    cost = np.full(n, 0.25)
    indices = np.arange(100, 105)
    labels = np.array([1, 0, 1, 0, 1])

    engine = PriorityRankingEngine()
    df_rank = engine.rank(
        signal_a=sig_a,
        signal_b=sig_b,
        signal_c=sig_c,
        signal_d=sig_d,
        expected_benefit=benefit,
        review_cost=cost,
        sample_index=indices,
        observed_label=labels,
    )

    required_columns = [
        "rank",
        "sample_index",
        "observed_label",
        "error_score",
        "expected_benefit",
        "review_cost",
        "priority_score",
        "signal_a",
        "signal_b",
        "signal_c",
        "signal_d",
    ]
    for col in required_columns:
        assert col in df_rank.columns


def test_configurable_fusion_weights():
    """Test custom weights for signal score fusion:
    w_a * A + w_b * B + w_c * C + w_d * D
    """
    sig_a = np.array([1.0, 0.0])
    sig_b = np.array([0.0, 1.0])
    sig_c = np.array([0.0, 0.0])
    sig_d = np.array([0.0, 0.0])

    # Default weights: 0.25 each -> sample 0 = 0.25, sample 1 = 0.25
    fused_default = fuse_scores(sig_a, sig_b, sig_c, sig_d)
    assert np.isclose(fused_default[0], 0.25)
    assert np.isclose(fused_default[1], 0.25)

    # Custom weights: w_a = 0.8, w_b = 0.2, w_c = 0.0, w_d = 0.0
    custom_weights = {"signal_a": 0.8, "signal_b": 0.2, "signal_c": 0.0, "signal_d": 0.0}
    fused_custom = fuse_scores(sig_a, sig_b, sig_c, sig_d, weights=custom_weights)
    assert np.isclose(fused_custom[0], 0.80)
    assert np.isclose(fused_custom[1], 0.20)


def test_input_validation_mismatched_length():
    """Test that mismatched input lengths raise ValueError."""
    sig_a = np.array([0.1, 0.2, 0.3])
    sig_b = np.array([0.1, 0.2])  # Length mismatch
    sig_c = np.array([0.1, 0.2, 0.3])
    sig_d = np.array([0.1, 0.2, 0.3])
    benefit = np.array([0.5, 0.5, 0.5])
    cost = np.array([0.5, 0.5, 0.5])

    engine = PriorityRankingEngine()
    with pytest.raises(ValueError, match="Length mismatch"):
        engine.rank(sig_a, sig_b, sig_c, sig_d, benefit, cost)


def test_input_validation_nan():
    """Test that NaN values in any input raise ValueError."""
    sig_a = np.array([0.1, np.nan, 0.3])
    sig_b = np.array([0.1, 0.2, 0.3])
    sig_c = np.array([0.1, 0.2, 0.3])
    sig_d = np.array([0.1, 0.2, 0.3])
    benefit = np.array([0.5, 0.5, 0.5])
    cost = np.array([0.5, 0.5, 0.5])

    engine = PriorityRankingEngine()
    with pytest.raises(ValueError, match="NaN"):
        engine.rank(sig_a, sig_b, sig_c, sig_d, benefit, cost)


def test_input_validation_inf():
    """Test that Inf values in any input raise ValueError."""
    sig_a = np.array([0.1, 0.2, 0.3])
    sig_b = np.array([0.1, 0.2, 0.3])
    sig_c = np.array([0.1, 0.2, 0.3])
    sig_d = np.array([0.1, 0.2, 0.3])
    benefit = np.array([0.5, np.inf, 0.5])
    cost = np.array([0.5, 0.5, 0.5])

    engine = PriorityRankingEngine()
    with pytest.raises(ValueError, match="Inf"):
        engine.rank(sig_a, sig_b, sig_c, sig_d, benefit, cost)


def test_input_validation_negative_cost():
    """Test that negative cost values raise ValueError."""
    sig_a = np.array([0.1, 0.2, 0.3])
    sig_b = np.array([0.1, 0.2, 0.3])
    sig_c = np.array([0.1, 0.2, 0.3])
    sig_d = np.array([0.1, 0.2, 0.3])
    benefit = np.array([0.5, 0.5, 0.5])
    cost = np.array([0.5, -0.1, 0.5])  # Negative cost

    engine = PriorityRankingEngine()
    with pytest.raises(ValueError, match="non-negative"):
        engine.rank(sig_a, sig_b, sig_c, sig_d, benefit, cost)


def test_input_validation_multidimensional():
    """Test that multi-dimensional inputs raise ValueError."""
    sig_a = np.ones((3, 2))  # 2D array
    sig_b = np.ones(3)
    sig_c = np.ones(3)
    sig_d = np.ones(3)
    benefit = np.ones(3)
    cost = np.ones(3)

    engine = PriorityRankingEngine()
    with pytest.raises(ValueError, match="1D shape"):
        engine.rank(sig_a, sig_b, sig_c, sig_d, benefit, cost)
