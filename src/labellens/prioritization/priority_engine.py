"""
Score Fusion & Priority Ranking Engine (Owner: Paras).
Fuses normalized signals into an aggregate Error Score, and ranks candidate samples via Priority = Benefit / Cost.
"""

from typing import Any, Dict, Optional
import numpy as np
import pandas as pd
from labellens.prioritization.benefit_model import ExpectedBenefitModel
from labellens.prioritization.cost_estimator import ReviewCostEstimator


class PriorityRankingEngine:
    """Combines detection signals, computes benefit-cost trade-offs, and builds the Top-K review queue."""

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        benefit_model: Optional[ExpectedBenefitModel] = None,
        cost_estimator: Optional[ReviewCostEstimator] = None,
    ):
        self.weights = weights or {
            "signal_a": 0.30,
            "signal_b": 0.30,
            "signal_c": 0.25,
            "signal_d": 0.15,
        }
        self.benefit_model = benefit_model or ExpectedBenefitModel()
        self.cost_estimator = cost_estimator or ReviewCostEstimator()

    def fuse_signals(self, signals_dict: Dict[str, np.ndarray]) -> np.ndarray:
        """Weighted linear fusion of normalized signal arrays into composite error score in [0, 1]^N."""
        total_weight = sum(self.weights.values())
        fused_score = np.zeros(len(next(iter(signals_dict.values()))))

        for sig_name, w in self.weights.items():
            if sig_name in signals_dict:
                fused_score += (w / total_weight) * signals_dict[sig_name]

        return fused_score

    def rank_candidates(
        self,
        X: np.ndarray,
        y: np.ndarray,
        signals_dict: Dict[str, np.ndarray],
        oof_probs: Optional[np.ndarray] = None,
        baseline_metrics: Optional[Dict[str, Any]] = None,
        top_k: Optional[int] = None,
    ) -> pd.DataFrame:
        """Produce the prioritized Top-K human review queue.

        Priority_i = Benefit_i / Cost_i

        Returns:
            DataFrame sorted descending by priority score.
        """
        n_samples = len(y)
        fused_error_score = self.fuse_signals(signals_dict)
        if oof_probs is not None:
            benefits = self.benefit_model.compute_expected_benefit(
                X=X,
                y=y,
                oof_probs=oof_probs,
                signals_dict=signals_dict,
                baseline_metrics=baseline_metrics,
            )
        else:
            benefits = self.benefit_model.compute_benefit(p_wrong=fused_error_score)
        costs = self.cost_estimator.compute_cost(X=X, y=y)

        priority_scores = benefits / (costs + 1e-8)

        df_rank = pd.DataFrame(
            {
                "sample_index": np.arange(n_samples),
                "observed_label": y,
                "error_score": fused_error_score,
                "expected_benefit": benefits,
                "review_cost": costs,
                "priority_score": priority_scores,
            }
        )

        for sig_name, scores in signals_dict.items():
            df_rank[sig_name] = scores

        df_rank = df_rank.sort_values(by="priority_score", ascending=False).reset_index(
            drop=True
        )

        if top_k is not None:
            df_rank = df_rank.head(top_k)

        return df_rank
