"""
Unit & Integration Tests for TASK 4.2 (Retraining & Metric Evaluation)
and TASK 4.3 (Priority vs Random Benchmark).
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from labellens.evaluation.retrainer import DownstreamRetrainer
from labellens.evaluation.benchmark_proof import BenchmarkProofEngine
from labellens.evaluation.curves import RecoveryCurveVisualizer
from labellens.synthetic.noise_generator import create_corrupted_benchmark


# ==============================================================================
# TASK 4.2: Retraining & Metric Evaluation Tests
# ==============================================================================

def test_task_4_2_retraining_and_metric_deltas(clean_arrays):
    """Test TASK 4.2 Step 1 to Step 4:
    - Step 1: Train baseline on original (noisy) data across LR, RF, XGB
    - Step 2: Train on corrected dataset (D_fixed)
    - Step 3: Compute Delta Accuracy, Delta F1, Delta BalancedAccuracy
    - Step 4: Produce report
    """
    X, y_clean = clean_arrays
    n_samples = len(y_clean)

    # Simulate noisy before data vs corrected after data
    y_noisy = y_clean.copy()
    corrupt_idx = [0, 1, 2, 3, 4]
    for idx in corrupt_idx:
        y_noisy[idx] = 1 - y_clean[idx]

    y_fixed = y_clean.copy()  # Corrections applied

    retrainer = DownstreamRetrainer(random_state=42, n_folds=3)

    summary_df, detailed_df = retrainer.compare_datasets(
        X_before=X,
        y_before=y_noisy,
        X_after=X,
        y_after=y_fixed,
        dataset_name="SyntheticTest",
    )

    # Step 4 Report verification
    assert len(summary_df) == 3  # LR, RF, XGB
    assert set(summary_df["model"]) == {"LR", "RF", "XGB"}
    assert "delta_f1" in summary_df.columns
    assert "delta_accuracy" in summary_df.columns
    assert "delta_balanced_acc" in summary_df.columns

    for _, row in summary_df.iterrows():
        assert row["after_f1"] >= row["before_f1"] - 0.05
        assert np.isclose(row["delta_f1"], row["after_f1"] - row["before_f1"])
        assert np.isclose(row["delta_accuracy"], row["after_accuracy"] - row["before_accuracy"])


# ==============================================================================
# TASK 4.3: Priority vs Random Benchmark Tests
# ==============================================================================

def test_task_4_3_priority_vs_random_simulation(clean_arrays):
    """Test TASK 4.3 Step 1 to Step 6:
    - Review budgets: 5%, 10%, 20%
    - Priority Top-K selection vs Random selection
    - Ground truth label correction simulation
    - Measure F1 recovery
    """
    X, y_clean = clean_arrays
    n_samples = len(y_clean)

    # Corrupt 20% of labels
    _, _, y_corrupted, error_mask, _ = create_corrupted_benchmark(
        X, y_clean, metadata={"dataset_name": "test"}, noise_rate=0.20, seed=42
    )

    # Perfect ranking: error indices placed first
    err_indices = np.where(error_mask)[0]
    clean_indices = np.where(~error_mask)[0]
    priority_ranking = np.concatenate([err_indices, clean_indices])

    engine = BenchmarkProofEngine(random_state=42, n_folds=3)
    sim_df = engine.run_budget_simulation(
        X_train=X,
        y_train_noisy=y_corrupted,
        y_train_clean=y_clean,
        priority_ranked_indices=priority_ranking,
        budgets=[0.05, 0.10, 0.20],
    )

    # Verify output contains baseline, priority 5/10/20, random 5/10/20, oracle
    assert len(sim_df) == 8  # Baseline + 3 Priority + 3 Random + Oracle
    assert "strategy" in sim_df.columns
    assert "f1_recovery" in sim_df.columns
    assert "errors_corrected" in sim_df.columns

    # Verify Priority recovers more errors than Random at every budget
    for b in [0.05, 0.10, 0.20]:
        p_row = sim_df[
            (sim_df["strategy"] == "Priority Ranking (LabelLens)")
            & (np.isclose(sim_df["budget_pct"], b))
        ].iloc[0]
        r_row = sim_df[
            (sim_df["strategy"] == "Random Review")
            & (np.isclose(sim_df["budget_pct"], b))
        ].iloc[0]

        assert p_row["errors_corrected"] >= r_row["errors_corrected"]
        assert p_row["f1_macro"] >= r_row["f1_macro"]


def test_task_4_3_multi_noise_benchmark(clean_arrays):
    """Test TASK 4.3 Step 7: Repeat across noise levels (5%, 10%, 20%)."""
    X, y_clean = clean_arrays

    def mock_priority_rank_fn(X_curr, y_curr):
        # Return indices sorted by disagreement with clean
        errs = (y_curr != y_clean).astype(int)
        # Add noise to ranking to be realistic
        rng = np.random.RandomState(42)
        score = errs * 0.8 + rng.uniform(0, 0.2, len(y_clean))
        ranked = np.argsort(-score)
        return pd.DataFrame({"sample_index": ranked})

    engine = BenchmarkProofEngine(random_state=42, n_folds=3)
    all_sim_df, summary_df = engine.run_multi_noise_benchmark(
        X_clean=X,
        y_clean=y_clean,
        priority_rank_fn=mock_priority_rank_fn,
        noise_rates=[0.05, 0.10, 0.20],
        budgets=[0.05, 0.10, 0.20],
        dataset_name="CleanArrayTest",
    )

    assert len(summary_df) == 9  # 3 noise levels x 3 budgets
    assert "noise_rate" in summary_df.columns
    assert "review_budget" in summary_df.columns
    assert "f1_advantage" in summary_df.columns

    # LabelLens F1 advantage should be >= 0 in all conditions
    for _, row in summary_df.iterrows():
        assert row["labellens_f1"] >= row["random_f1"] - 0.05


def test_task_4_3_visualization_curves(tmp_path, clean_arrays):
    """Test TASK 4.3 Step 8: Visualizer generates and saves recovery curves."""
    X, y_clean = clean_arrays

    _, _, y_corrupted, error_mask, _ = create_corrupted_benchmark(
        X, y_clean, metadata={"dataset_name": "test"}, noise_rate=0.10, seed=42
    )

    err_indices = np.where(error_mask)[0]
    clean_indices = np.where(~error_mask)[0]
    priority_ranking = np.concatenate([err_indices, clean_indices])

    engine = BenchmarkProofEngine(random_state=42, n_folds=3)
    sim_df = engine.run_budget_simulation(
        X_train=X,
        y_train_noisy=y_corrupted,
        y_train_clean=y_clean,
        priority_ranked_indices=priority_ranking,
        budgets=[0.05, 0.10, 0.20],
    )

    visualizer = RecoveryCurveVisualizer()
    plot_path = tmp_path / "recovery_curve.png"
    visualizer.plot_recovery_curves(sim_df, save_path=plot_path)

    assert plot_path.exists()
    assert plot_path.stat().st_size > 0
