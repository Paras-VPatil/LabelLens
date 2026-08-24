"""
Final End-to-End Project Acceptance Test (4-Week Closed-Loop Pipeline).
Tests the complete unified workflow:
  Week 1: Data Ingestion & Baseline 5-Fold OOF Probabilities
  Week 2: Detection Signal Extraction (Signals A, B, C, D) & Ground Truth Non-Leakage
  Week 3: Expected Benefit, Review Cost & Priority Score Fusion
  Week 4: Dataset Versioning (D_0 -> D_fixed), Multi-Model Retraining (LR, RF, XGB)
          and Priority vs Random Review Benchmark Proof.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from labellens.ingestion.loader import DataLoader
from labellens.ingestion.profiler import DataProfiler
from labellens.ingestion.preprocessor import DataPreprocessor
from labellens.baseline.oof_estimator import OutOfFoldEstimator
from labellens.signals.signal_extractor import SignalExtractor
from labellens.prioritization.benefit_model import ExpectedBenefitModel
from labellens.prioritization.cost_estimator import ReviewCostEstimator
from labellens.prioritization.priority_engine import PriorityRankingEngine
from labellens.correction.versioning import DatasetVersionManager
from labellens.correction.audit_logger import AuditLogger
from labellens.evaluation.retrainer import DownstreamRetrainer
from labellens.evaluation.benchmark_proof import BenchmarkProofEngine
from labellens.synthetic.noise_generator import create_corrupted_benchmark


def test_full_pipeline_end_to_end_breast_cancer():
    """Complete 4-Week End-to-End Pipeline Execution on Breast Cancer Dataset (N=569)."""
    # -------------------------------------------------------------
    # WEEK 1: Ingestion, Profiling & Baseline OOF
    # -------------------------------------------------------------
    loader = DataLoader()
    df_raw = loader.load_builtin_dataset("breast_cancer")
    X_raw, y_raw = loader.split_features_target(df_raw, target_column="target")

    profiler = DataProfiler()
    profile_meta = profiler.profile(X_raw, y_raw)
    assert profile_meta["n_samples"] == 569
    assert profile_meta["n_features"] == 30

    preprocessor = DataPreprocessor(scaling="standard")
    X_clean, y_clean = preprocessor.fit_transform(X_raw, y_raw)
    n_samples = len(y_clean)

    # Inject synthetic 10% label noise to create real corruption
    _, _, y_noisy, error_mask, _ = create_corrupted_benchmark(
        X=X_clean,
        y=y_clean,
        metadata={"dataset_name": "breast_cancer"},
        noise_rate=0.10,
        seed=42,
    )
    assert int(error_mask.sum()) == int(round(569 * 0.10))

    # Baseline 5-Fold OOF Probabilities
    oof_estimator = OutOfFoldEstimator(n_splits=5, random_state=42)
    oof_probs, all_oof = oof_estimator.compute_oof_probabilities(X_clean, y_noisy)

    assert oof_probs.shape == (569, 2)
    assert not np.isnan(oof_probs).any()
    assert not np.isinf(oof_probs).any()
    assert np.allclose(oof_probs.sum(axis=1), 1.0)

    # -------------------------------------------------------------
    # WEEK 2: Detection Signals (A, B, C, D) & Non-Leakage
    # -------------------------------------------------------------
    signal_extractor = SignalExtractor(random_state=42)
    signals = signal_extractor.extract_all_signals(
        X=X_clean, y=y_noisy, oof_probs=oof_probs, all_model_oof=all_oof
    )

    for sig_name in ["signal_a", "signal_b", "signal_c", "signal_d"]:
        arr = signals[sig_name]
        assert arr.shape == (569,)
        assert not np.isnan(arr).any()
        assert not np.isinf(arr).any()
        assert np.all(arr >= 0.0) and np.all(arr <= 1.0)

    # -------------------------------------------------------------
    # WEEK 3: Benefit, Cost & Priority Engine
    # -------------------------------------------------------------
    benefit_model = ExpectedBenefitModel()
    expected_benefit = benefit_model.compute_expected_benefit(
        X=X_clean, y=y_noisy, oof_probs=oof_probs, signals_dict=signals
    )
    assert expected_benefit.shape == (569,)

    cost_estimator = ReviewCostEstimator()
    review_cost = cost_estimator.compute_cost(X=X_clean, y=y_noisy)
    assert review_cost.shape == (569,)
    assert np.all(review_cost > 0)

    priority_engine = PriorityRankingEngine()
    ranked_queue = priority_engine.rank(
        signal_a=signals["signal_a"],
        signal_b=signals["signal_b"],
        signal_c=signals["signal_c"],
        signal_d=signals["signal_d"],
        expected_benefit=expected_benefit,
        review_cost=review_cost,
        sample_index=np.arange(n_samples),
        observed_label=y_noisy,
    )
    assert len(ranked_queue) == 569
    assert ranked_queue["priority_score"].is_monotonic_decreasing
    assert ranked_queue["rank"].tolist() == list(range(1, 570))

    # -------------------------------------------------------------
    # WEEK 4: Correction, Versioning & Audit Logging (Task 4.1)
    # -------------------------------------------------------------
    vm = DatasetVersionManager()
    vm.register_version("D_0", X_clean, y_noisy, metadata={"status": "initial_noisy"})

    # Review Top 10% candidate samples
    n_review_10 = int(round(569 * 0.10))
    top_indices = ranked_queue["sample_index"].iloc[:n_review_10].to_numpy()

    # Simulate review: correct genuine errors
    corrections = {}
    audit_logger = AuditLogger()
    for idx in top_indices:
        if y_noisy[idx] != y_clean[idx]:
            corrections[int(idx)] = int(y_clean[idx])
            audit_logger.log_action(
                sample_index=int(idx),
                original_label=int(y_noisy[idx]),
                reviewed_label=int(y_clean[idx]),
                confidence=0.99,
                reason="Priority reviewed correction",
            )

    d_fixed = vm.apply_corrections(
        source_version_id="D_0",
        target_version_id="D_fixed",
        corrections=corrections,
        audit_note=f"Corrected {len(corrections)} errors from top 10% queue",
    )

    # Immutability & Audit checks
    assert not np.array_equal(vm.get_version("D_0")["y"], d_fixed["y"])
    assert vm.get_version("D_0")["y"].shape == (569,)
    assert d_fixed["y"].shape == (569,)
    assert len(audit_logger.export_to_dataframe()) == len(corrections)

    # -------------------------------------------------------------
    # WEEK 4: Downstream Retraining & Metric Deltas (Task 4.2)
    # -------------------------------------------------------------
    retrainer = DownstreamRetrainer(random_state=42, n_folds=3)
    summary_df, detailed_df = retrainer.compare_datasets(
        X_before=X_clean,
        y_before=y_noisy,
        X_after=X_clean,
        y_after=d_fixed["y"],
        dataset_name="Breast Cancer",
    )

    assert len(summary_df) == 3  # LR, RF, XGB
    for _, row in summary_df.iterrows():
        # Every model must improve downstream F1 and accuracy
        assert row["delta_f1"] > 0.05
        assert row["delta_accuracy"] > 0.05

    # -------------------------------------------------------------
    # WEEK 4: Priority vs Random Benchmark Proof (Task 4.3)
    # -------------------------------------------------------------
    proof_engine = BenchmarkProofEngine(random_state=42, n_folds=3)
    sim_df = proof_engine.run_budget_simulation(
        X_train=X_clean,
        y_train_noisy=y_noisy,
        y_train_clean=y_clean,
        priority_ranked_indices=ranked_queue["sample_index"].to_numpy(),
        budgets=[0.05, 0.10, 0.20],
    )

    # Verify LabelLens (Priority) consistently beats Random review
    for b in [0.05, 0.10, 0.20]:
        p_row = sim_df[
            (sim_df["strategy"] == "Priority Ranking (LabelLens)")
            & (np.isclose(sim_df["budget_pct"], b))
        ].iloc[0]
        r_row = sim_df[
            (sim_df["strategy"] == "Random Review")
            & (np.isclose(sim_df["budget_pct"], b))
        ].iloc[0]

        assert p_row["errors_corrected"] > r_row["errors_corrected"]
        assert p_row["f1_macro"] >= r_row["f1_macro"]


def test_leakage_protection_guarantee():
    """Verify strict architectural ground-truth leakage protection across modules."""
    import inspect

    # 1. Detection Signals: Extractors cannot accept corruption mask
    extractor = SignalExtractor()
    sig_params = inspect.signature(extractor.extract_all_signals).parameters
    assert "corruption_mask" not in sig_params
    assert "error_mask" not in sig_params
    assert "mask" not in sig_params

    # 2. Benefit Model: Cannot accept corruption mask
    benefit_model = ExpectedBenefitModel()
    b_params = inspect.signature(benefit_model.compute_expected_benefit).parameters
    assert "corruption_mask" not in b_params
    assert "error_mask" not in b_params

    # 3. Cost Estimator: Cannot accept corruption mask
    cost_estimator = ReviewCostEstimator()
    c_params = inspect.signature(cost_estimator.compute_cost).parameters
    assert "corruption_mask" not in c_params
    assert "error_mask" not in c_params

    # 4. Priority Engine: Cannot accept corruption mask
    engine = PriorityRankingEngine()
    p_params = inspect.signature(engine.rank).parameters
    assert "corruption_mask" not in p_params
    assert "error_mask" not in p_params
