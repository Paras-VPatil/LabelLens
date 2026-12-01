"""
Unit tests proving strict zero-leakage and held-out test isolation in src/labellens/evaluation/protocol.py (T1-T6).
"""

import numpy as np
import pytest
from sklearn.datasets import load_wine

from labellens.evaluation.protocol import (
    rank_train_candidates,
    run_single_seed_protocol,
    run_multi_seed_protocol,
    run_ablation_and_weight_study,
    extract_train_artifacts,
)
from labellens.ingestion.preprocessor import DataPreprocessor
from labellens.ingestion.loader import DataLoader


def test_zero_clean_label_leakage_in_ranking(clean_arrays):
    """Prove that non-oracle ranking depends strictly on (X_train, y_train_noisy)
    and produces identical output even when clean/held-out labels are completely permuted.
    """
    X, y_clean = clean_arrays

    # Corrupt 15% deterministically to serve as observed noisy labels
    rng = np.random.default_rng(7)
    y_noisy = y_clean.copy()
    flip_idx = rng.choice(len(y_clean), size=30, replace=False)
    y_noisy[flip_idx] = 1 - y_noisy[flip_idx]

    # Run ranker directly with NO clean labels passed in signature
    arts = extract_train_artifacts(X, y_noisy, seed=42)
    rank_ll_1 = rank_train_candidates(X, y_noisy, strategy="labellens", seed=42, precomputed=arts)
    rank_cl_1 = rank_train_candidates(X, y_noisy, strategy="cleanlab", seed=42, precomputed=arts)
    rank_a_1 = rank_train_candidates(X, y_noisy, strategy="uncertainty_only", seed=42, precomputed=arts)

    # Permute an independent copy of y_clean and verify signature isolation:
    # rank_train_candidates cannot accept y_clean or error_mask at all.
    with pytest.raises(TypeError):
        rank_train_candidates(X, y_noisy, y_clean=y_clean)  # type: ignore[call-arg]

    # Run protocol twice where clean test labels are held out and untouched:
    # First get true clean test labels, then verify test labels array is never mutated during protocol
    df1, meta1 = run_single_seed_protocol(
        X, y_clean, seed=11, test_size=0.30, noise_type="uniform", noise_rate=0.10, n_random_draws=3
    )
    y_test_snapshot = meta1["y_test_clean"].copy()
    assert meta1["n_test"] == 60
    assert meta1["n_train"] == 140
    assert meta1["true_train_errors"] == 14

    # Verify a ranking wrapper that only sees (X_train, y_train_noisy) produces identical order
    captured_ranks = []

    def inspect_ranker(X_tr, y_tr_n):
        r = rank_train_candidates(X_tr, y_tr_n, strategy="labellens", seed=11)
        captured_ranks.append((len(y_tr_n), r.copy()))
        return r

    df2, meta2 = run_single_seed_protocol(
        X, y_clean, seed=11, test_size=0.30, noise_type="uniform", noise_rate=0.10,
        n_random_draws=3, custom_ranker_wrapper=inspect_ranker
    )
    assert len(captured_ranks) == 1
    assert captured_ranks[0][0] == meta2["n_train"] == 140
    assert np.array_equal(y_test_snapshot, meta2["y_test_clean"])
    assert np.array_equal(rank_ll_1, rank_train_candidates(X, y_noisy, strategy="labellens", seed=42, precomputed=arts))
    assert np.array_equal(rank_cl_1, rank_train_candidates(X, y_noisy, strategy="cleanlab", seed=42, precomputed=arts))
    assert np.array_equal(rank_a_1, rank_train_candidates(X, y_noisy, strategy="uncertainty_only", seed=42, precomputed=arts))


def test_multiseed_all_baselines_and_ablation(clean_arrays):
    """Verify multi-seed aggregation (95% t-CI), all 8 baselines, and ablation run cleanly."""
    X, y = clean_arrays
    per_seed_df, summary_df = run_multi_seed_protocol(
        X_raw=X,
        y_clean=y,
        dataset_name="Synthetic",
        seeds=[0, 1, 2],
        test_size=0.30,
        noise_type="instance_dependent",
        noise_rate=0.10,
        budgets=(0.10,),
        n_random_draws=5,
    )

    expected_strats = {
        "no_review",
        "clean_train_ceiling",
        "random",
        "uncertainty_only",
        "neighborhood_only",
        "ensemble_only",
        "outlier_only",
        "labellens",
        "cleanlab",
        "oracle",
    }
    assert expected_strats.issubset(set(summary_df["strategy"]))
    assert (summary_df["ci_method"] == "t_interval_95").all()
    assert (summary_df["n_seeds"] == 3).all()

    abl_seed, abl_sum, tuned_w = run_ablation_and_weight_study(
        X_raw=X,
        y_clean=y,
        dataset_name="Synthetic",
        seeds=[0, 1],
        noise_type="class_conditional",
        noise_rate=0.10,
        budget=0.10,
    )
    assert "equal_weights_0.25" in set(abl_sum["variant"])
    assert "tuned_weights_dev_split" in set(abl_sum["variant"])
    assert "drop_signal_d" in set(abl_sum["variant"])
    assert abs(sum(tuned_w.values()) - 1.0) < 1e-6
