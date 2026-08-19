"""
Tests for Benefit-Cost Modeling and Priority Ranking Engine (Week 3).
"""

from labellens.prioritization.priority_engine import PriorityRankingEngine
from labellens.signals.signal_extractor import SignalExtractor
from labellens.baseline.oof_estimator import OutOfFoldEstimator


def test_priority_ranking(clean_arrays):
    X, y = clean_arrays
    oof = OutOfFoldEstimator(n_splits=3, random_state=42)
    oof_probs, all_oof = oof.compute_oof_probabilities(X, y)

    extractor = SignalExtractor(random_state=42)
    signals = extractor.extract_all_signals(X, y, oof_probs, all_oof)

    engine = PriorityRankingEngine()
    ranked_queue = engine.rank_candidates(X, y, signals, top_k=20)

    assert len(ranked_queue) == 20
    assert "priority_score" in ranked_queue.columns
    assert "sample_index" in ranked_queue.columns
    # Ensure descending order
    assert ranked_queue["priority_score"].is_monotonic_decreasing
