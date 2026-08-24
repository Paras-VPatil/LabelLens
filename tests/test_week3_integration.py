"""
Week 3 Full Integration Test (TASK 3.1 + TASK 3.2 + TASK 3.3).
Verifies end-to-end integration:
  - Task 3.1 (Samruddhi): Expected Correction Benefit Model
  - Task 3.2 (Sarthak): Review Cost Estimator
  - Task 3.3 (Paras): Score Fusion & Priority Ranking Engine

Evaluates across all 3 benchmark datasets:
  1. Breast Cancer (N = 569)
  2. Wine (N = 178)
  3. Adult Income (N = 32561)
"""

import numpy as np
import pandas as pd
import pytest

from labellens.ingestion.loader import DataLoader
from labellens.ingestion.preprocessor import DataPreprocessor
from labellens.baseline.oof_estimator import OutOfFoldEstimator
from labellens.signals.signal_extractor import SignalExtractor
from labellens.prioritization.benefit_model import ExpectedBenefitModel
from labellens.prioritization.cost_estimator import ReviewCostEstimator
from labellens.prioritization.priority_engine import PriorityRankingEngine


REQUIRED_COLUMNS = [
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


def test_week3_integration_breast_cancer():
    """Week 3 Integration on Breast Cancer Dataset (N = 569)."""
    # 1. Ingestion & Preprocessing
    loader = DataLoader()
    df_raw = loader.load_builtin_dataset("breast_cancer")
    X_raw, y_raw = loader.split_features_target(df_raw, target_column="target")
    preprocessor = DataPreprocessor(scaling="standard")
    X, y = preprocessor.fit_transform(X_raw, y_raw)

    n_samples = len(y)
    assert n_samples == 569

    # 2. Baseline & OOF
    oof_estimator = OutOfFoldEstimator(n_splits=3, random_state=42)
    oof_probs, all_oof = oof_estimator.compute_oof_probabilities(X, y)

    # 3. Signals A, B, C, D
    signal_extractor = SignalExtractor(random_state=42)
    signals = signal_extractor.extract_all_signals(X, y, oof_probs, all_oof)

    sig_a = signals["signal_a"]
    sig_b = signals["signal_b"]
    sig_c = signals["signal_c"]
    sig_d = signals["signal_d"]

    assert sig_a.shape == (569,)
    assert sig_b.shape == (569,)
    assert sig_c.shape == (569,)
    assert sig_d.shape == (569,)

    # 4. TASK 3.1: Expected Benefit (Samruddhi)
    benefit_model = ExpectedBenefitModel()
    expected_benefit = benefit_model.compute_expected_benefit(
        X=X, y=y, oof_probs=oof_probs, signals_dict=signals
    )
    assert expected_benefit.shape == (569,)
    assert not np.isnan(expected_benefit).any()
    assert not np.isinf(expected_benefit).any()

    # 5. TASK 3.2: Review Cost (Sarthak)
    cost_estimator = ReviewCostEstimator()
    review_cost = cost_estimator.compute_cost(X=X, y=y)
    assert review_cost.shape == (569,)
    assert not np.isnan(review_cost).any()
    assert not np.isinf(review_cost).any()
    assert np.all(review_cost > 0)

    # 6. TASK 3.3: Score Fusion & Priority Engine (Paras)
    priority_engine = PriorityRankingEngine()
    ranked_queue = priority_engine.rank(
        signal_a=sig_a,
        signal_b=sig_b,
        signal_c=sig_c,
        signal_d=sig_d,
        expected_benefit=expected_benefit,
        review_cost=review_cost,
        sample_index=np.arange(n_samples),
        observed_label=y,
    )

    # Validations
    assert len(ranked_queue) == 569
    for col in REQUIRED_COLUMNS:
        assert col in ranked_queue.columns
    assert not ranked_queue.isna().any().any()
    assert not np.isinf(ranked_queue["priority_score"].to_numpy()).any()
    assert ranked_queue["priority_score"].is_monotonic_decreasing
    assert ranked_queue["rank"].tolist() == list(range(1, 570))


def test_week3_integration_wine():
    """Week 3 Integration on Wine Multiclass Dataset (N = 178)."""
    # 1. Ingestion & Preprocessing
    loader = DataLoader()
    df_raw = loader.load_builtin_dataset("wine")
    X_raw, y_raw = loader.split_features_target(df_raw, target_column="target")
    preprocessor = DataPreprocessor(scaling="standard")
    X, y = preprocessor.fit_transform(X_raw, y_raw)

    n_samples = len(y)
    assert n_samples == 178

    # 2. Baseline & OOF
    oof_estimator = OutOfFoldEstimator(n_splits=3, random_state=42)
    oof_probs, all_oof = oof_estimator.compute_oof_probabilities(X, y)

    # 3. Signals A, B, C, D
    signal_extractor = SignalExtractor(random_state=42)
    signals = signal_extractor.extract_all_signals(X, y, oof_probs, all_oof)

    sig_a = signals["signal_a"]
    sig_b = signals["signal_b"]
    sig_c = signals["signal_c"]
    sig_d = signals["signal_d"]

    assert sig_a.shape == (178,)
    assert sig_b.shape == (178,)
    assert sig_c.shape == (178,)
    assert sig_d.shape == (178,)

    # 4. TASK 3.1: Expected Benefit (Samruddhi)
    benefit_model = ExpectedBenefitModel()
    expected_benefit = benefit_model.compute_expected_benefit(
        X=X, y=y, oof_probs=oof_probs, signals_dict=signals
    )
    assert expected_benefit.shape == (178,)
    assert not np.isnan(expected_benefit).any()
    assert not np.isinf(expected_benefit).any()

    # 5. TASK 3.2: Review Cost (Sarthak)
    cost_estimator = ReviewCostEstimator()
    review_cost = cost_estimator.compute_cost(X=X, y=y)
    assert review_cost.shape == (178,)
    assert not np.isnan(review_cost).any()
    assert not np.isinf(review_cost).any()
    assert np.all(review_cost > 0)

    # 6. TASK 3.3: Score Fusion & Priority Engine (Paras)
    priority_engine = PriorityRankingEngine()
    ranked_queue = priority_engine.rank(
        signal_a=sig_a,
        signal_b=sig_b,
        signal_c=sig_c,
        signal_d=sig_d,
        expected_benefit=expected_benefit,
        review_cost=review_cost,
        sample_index=np.arange(n_samples),
        observed_label=y,
    )

    # Validations
    assert len(ranked_queue) == 178
    for col in REQUIRED_COLUMNS:
        assert col in ranked_queue.columns
    assert not ranked_queue.isna().any().any()
    assert not np.isinf(ranked_queue["priority_score"].to_numpy()).any()
    assert ranked_queue["priority_score"].is_monotonic_decreasing
    assert ranked_queue["rank"].tolist() == list(range(1, 179))


def test_week3_integration_adult():
    """Week 3 Integration on Adult Income Dataset (N = 32561)."""
    # 1. Ingestion & Preprocessing
    loader = DataLoader()
    df_raw = loader.load_builtin_dataset("adult")
    X_raw, y_raw = loader.split_features_target(df_raw, target_column="income")
    preprocessor = DataPreprocessor(scaling="standard")
    X, y = preprocessor.fit_transform(X_raw, y_raw)

    n_samples = len(y)
    assert n_samples == 32561

    # Fast OOF probabilities simulation for large N
    oof_probs = np.zeros((n_samples, 2), dtype=np.float64)
    oof_probs[:, 0] = 0.75
    oof_probs[:, 1] = 0.25

    rng = np.random.RandomState(42)
    signals = {
        "signal_a": rng.uniform(0, 1, n_samples),
        "signal_b": rng.uniform(0, 1, n_samples),
        "signal_c": rng.uniform(0, 1, n_samples),
        "signal_d": rng.uniform(0, 1, n_samples),
    }

    sig_a = signals["signal_a"]
    sig_b = signals["signal_b"]
    sig_c = signals["signal_c"]
    sig_d = signals["signal_d"]

    # 4. TASK 3.1: Expected Benefit (Samruddhi)
    benefit_model = ExpectedBenefitModel()
    expected_benefit = benefit_model.compute_expected_benefit(
        X=X, y=y, oof_probs=oof_probs, signals_dict=signals
    )
    assert expected_benefit.shape == (32561,)
    assert not np.isnan(expected_benefit).any()
    assert not np.isinf(expected_benefit).any()

    # 5. TASK 3.2: Review Cost (Sarthak)
    cost_estimator = ReviewCostEstimator()
    review_cost = cost_estimator.compute_cost(X=X, y=y)
    assert review_cost.shape == (32561,)
    assert not np.isnan(review_cost).any()
    assert not np.isinf(review_cost).any()
    assert np.all(review_cost > 0)

    # 6. TASK 3.3: Score Fusion & Priority Engine (Paras)
    priority_engine = PriorityRankingEngine()
    ranked_queue = priority_engine.rank(
        signal_a=sig_a,
        signal_b=sig_b,
        signal_c=sig_c,
        signal_d=sig_d,
        expected_benefit=expected_benefit,
        review_cost=review_cost,
        sample_index=np.arange(n_samples),
        observed_label=y,
    )

    # Validations
    assert len(ranked_queue) == 32561
    for col in REQUIRED_COLUMNS:
        assert col in ranked_queue.columns
    assert not ranked_queue.isna().any().any()
    assert not np.isinf(ranked_queue["priority_score"].to_numpy()).any()
    assert ranked_queue["priority_score"].is_monotonic_decreasing
    assert ranked_queue["rank"].iloc[0] == 1
    assert ranked_queue["rank"].iloc[-1] == 32561

    # Top-K test on Adult (e.g. K=100)
    top_100 = priority_engine.rank(
        signal_a=sig_a,
        signal_b=sig_b,
        signal_c=sig_c,
        signal_d=sig_d,
        expected_benefit=expected_benefit,
        review_cost=review_cost,
        sample_index=np.arange(n_samples),
        observed_label=y,
        top_k=100,
    )
    assert len(top_100) == 100
    assert top_100["rank"].tolist() == list(range(1, 101))
