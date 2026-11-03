"""
Score Fusion & Priority Ranking Engine (Owner: Paras).
TASK 3.3: Fuses normalized detection signals (A, B, C, D) into an aggregate Error Score,
and ranks candidate samples via Priority = ExpectedBenefit / (ReviewCost + epsilon).
"""

from typing import Any, Dict, List, Optional, Union
import numpy as np
import pandas as pd
from labellens.prioritization.benefit_model import ExpectedBenefitModel
from labellens.prioritization.cost_estimator import ReviewCostEstimator


class PriorityRankingEngine:
    """
    Combines detection signals, computes benefit-cost trade-offs, and builds the Top-K review queue.

    Workflow:
        1. Gather signals (A, B, C, D), expected benefit, review cost, sample indices, observed labels.
        2. Validate input shapes (N,), check for NaN/Inf, and verify non-negative costs.
        3. Fuse signals into composite ErrorScore_i = sum(w_k * S_k,i).
        4. Compute Priority_i = ExpectedBenefit_i / (ReviewCost_i + epsilon).
        5. Rank candidate samples by Priority descending.
        6. Return Top-K review queue as structured DataFrame.
    """

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        epsilon: float = 1e-8,
        benefit_model: Optional[ExpectedBenefitModel] = None,
        cost_estimator: Optional[ReviewCostEstimator] = None,
    ):
        """
        Initialize PriorityRankingEngine.

        Args:
            weights: Dictionary mapping signal names to linear fusion weights.
                     Defaults to equal weights: {'signal_a': 0.25, 'signal_b': 0.25, 'signal_c': 0.25, 'signal_d': 0.25}.
            epsilon: Numerical protection factor against division by zero when review_cost is zero.
            benefit_model: ExpectedBenefitModel instance for computing expected benefits if needed.
            cost_estimator: ReviewCostEstimator instance for computing review costs if needed.
        """
        self.weights = weights or {
            "signal_a": 0.25,
            "signal_b": 0.25,
            "signal_c": 0.25,
            "signal_d": 0.25,
        }
        self.epsilon = epsilon
        self.benefit_model = benefit_model or ExpectedBenefitModel(weights=self.weights)
        self.cost_estimator = cost_estimator or ReviewCostEstimator()

    @staticmethod
    def validate_inputs(
        signal_a: np.ndarray,
        signal_b: np.ndarray,
        signal_c: np.ndarray,
        signal_d: np.ndarray,
        expected_benefit: np.ndarray,
        review_cost: np.ndarray,
        sample_index: Optional[np.ndarray] = None,
        observed_label: Optional[np.ndarray] = None,
    ) -> None:
        """
        Validate all input vectors for TASK 3.3:
        - All inputs must have 1D shape (N,).
        - All lengths must be strictly equal (len(A) == len(B) == len(C) == len(D) == len(benefit) == len(cost)).
        - No NaN values allowed.
        - No Inf values allowed.
        - Review cost must be non-negative (cost >= 0).

        Raises:
            ValueError: If any input fails validation criteria.
        """
        input_dict = {
            "signal_a": np.asarray(signal_a),
            "signal_b": np.asarray(signal_b),
            "signal_c": np.asarray(signal_c),
            "signal_d": np.asarray(signal_d),
            "expected_benefit": np.asarray(expected_benefit),
            "review_cost": np.asarray(review_cost),
        }
        if sample_index is not None:
            input_dict["sample_index"] = np.asarray(sample_index)
        if observed_label is not None:
            input_dict["observed_label"] = np.asarray(observed_label)

        # 1. Validate 1D shape (N,)
        for name, arr in input_dict.items():
            if arr.ndim != 1:
                raise ValueError(
                    f"Input '{name}' must have 1D shape (N,), but got shape {arr.shape}"
                )

        # 2. Validate equal lengths across all inputs
        ref_name = "signal_a"
        n = len(input_dict[ref_name])
        for name, arr in input_dict.items():
            if len(arr) != n:
                raise ValueError(
                    f"Length mismatch: '{ref_name}' has length {n}, but '{name}' has length {len(arr)}"
                )

        # 3. Validate no NaN and no Inf
        for name, arr in input_dict.items():
            if np.issubdtype(arr.dtype, np.number):
                if np.isnan(arr).any():
                    raise ValueError(f"Input '{name}' contains NaN values")
                if np.isinf(arr).any():
                    raise ValueError(f"Input '{name}' contains Inf values")

        # 4. Validate non-negative costs
        cost_arr = input_dict["review_cost"]
        if (cost_arr < 0).any():
            raise ValueError("Review cost must be non-negative (cost >= 0)")

    def fuse_signals(
        self,
        signals_dict: Optional[Dict[str, np.ndarray]] = None,
        signal_a: Optional[np.ndarray] = None,
        signal_b: Optional[np.ndarray] = None,
        signal_c: Optional[np.ndarray] = None,
        signal_d: Optional[np.ndarray] = None,
        weights: Optional[Dict[str, float]] = None,
    ) -> np.ndarray:
        """
        Weighted linear fusion of normalized signal arrays into composite Error Score in [0, 1]^N.

        Formula:
            ErrorScore_i = w_A * S_A,i + w_B * S_B,i + w_C * S_C,i + w_D * S_D,i

        Args:
            signals_dict: Optional dictionary of signals {'signal_a': arr, ...}.
            signal_a: Optional 1D array for Signal A (Uncertainty).
            signal_b: Optional 1D array for Signal B (Neighborhood).
            signal_c: Optional 1D array for Signal C (Ensemble/Disagreement).
            signal_d: Optional 1D array for Signal D (Outlierness).
            weights: Optional custom weights mapping overriding default weights.

        Returns:
            fused_score: 1D float64 array of shape (N,).
        """
        active_weights = weights if weights is not None else self.weights
        total_weight = sum(active_weights.values())
        if total_weight == 0:
            raise ValueError("Sum of fusion weights cannot be zero")

        if signals_dict is None:
            if (
                signal_a is None
                or signal_b is None
                or signal_c is None
                or signal_d is None
            ):
                raise ValueError(
                    "Either signals_dict or all four individual signals (signal_a, signal_b, signal_c, signal_d) must be provided."
                )
            signals_dict = {
                "signal_a": np.asarray(signal_a, dtype=np.float64),
                "signal_b": np.asarray(signal_b, dtype=np.float64),
                "signal_c": np.asarray(signal_c, dtype=np.float64),
                "signal_d": np.asarray(signal_d, dtype=np.float64),
            }

        # Handle alias key mappings
        canonical_signals = {
            "signal_a": signals_dict.get("signal_a", signals_dict.get("uncertainty")),
            "signal_b": signals_dict.get("signal_b", signals_dict.get("neighborhood")),
            "signal_c": signals_dict.get("signal_c", signals_dict.get("disagreement", signals_dict.get("ensemble"))),
            "signal_d": signals_dict.get("signal_d", signals_dict.get("outlierness")),
            "signal_e": signals_dict.get("signal_e", signals_dict.get("conflict")),
        }

        # Determine output length
        first_arr = next(
            (v for v in canonical_signals.values() if v is not None),
            next(iter(signals_dict.values())),
        )
        n = len(first_arr)
        fused_score = np.zeros(n, dtype=np.float64)

        for sig_name, w in active_weights.items():
            norm_w = w / total_weight
            if sig_name in canonical_signals and canonical_signals[sig_name] is not None:
                fused_score += norm_w * np.asarray(canonical_signals[sig_name], dtype=np.float64)
            elif sig_name in signals_dict and signals_dict[sig_name] is not None:
                fused_score += norm_w * np.asarray(signals_dict[sig_name], dtype=np.float64)

        return np.clip(fused_score, 0.0, 1.0)

    def calculate_priority(
        self,
        expected_benefit: np.ndarray,
        review_cost: np.ndarray,
        epsilon: Optional[float] = None,
    ) -> np.ndarray:
        """
        Calculate priority score for each candidate sample:
            Priority_i = ExpectedBenefit_i / (ReviewCost_i + epsilon)

        Args:
            expected_benefit: Expected benefit array B_i.
            review_cost: Review cost array C_i.
            epsilon: Optional epsilon to prevent division by zero.

        Returns:
            priority_scores: Array of priority scores.
        """
        eps = self.epsilon if epsilon is None else epsilon
        b = np.asarray(expected_benefit, dtype=np.float64)
        c = np.asarray(review_cost, dtype=np.float64)
        return b / (c + eps)

    def rank(
        self,
        signal_a: np.ndarray,
        signal_b: np.ndarray,
        signal_c: np.ndarray,
        signal_d: np.ndarray,
        expected_benefit: np.ndarray,
        review_cost: np.ndarray,
        sample_index: Optional[np.ndarray] = None,
        observed_label: Optional[np.ndarray] = None,
        top_k: Optional[int] = None,
        weights: Optional[Dict[str, float]] = None,
        epsilon: Optional[float] = None,
        signal_e: Optional[np.ndarray] = None,
    ) -> pd.DataFrame:
        """
        Execute Step 1 through Step 7 of TASK 3.3 Score Fusion & Priority Ranking.

        Args:
            signal_a: Detection Signal A array of shape (N,).
            signal_b: Detection Signal B array of shape (N,).
            signal_c: Detection Signal C array of shape (N,).
            signal_d: Detection Signal D array of shape (N,).
            expected_benefit: Expected benefit array of shape (N,).
            review_cost: Review cost array of shape (N,).
            sample_index: Optional sample indices array of shape (N,). Defaults to 0..N-1.
            observed_label: Optional observed labels array of shape (N,).
            top_k: Optional integer K to return only Top-K ranked samples.
            weights: Optional custom signal fusion weights.
            epsilon: Optional epsilon for cost protection.

        Returns:
            DataFrame containing ranked candidate samples with columns:
            ['rank', 'sample_index', 'observed_label', 'error_score', 'expected_benefit',
             'review_cost', 'priority_score', 'signal_a', 'signal_b', 'signal_c', 'signal_d']
        """
        # Step 2: Validate inputs
        self.validate_inputs(
            signal_a=signal_a,
            signal_b=signal_b,
            signal_c=signal_c,
            signal_d=signal_d,
            expected_benefit=expected_benefit,
            review_cost=review_cost,
            sample_index=sample_index,
            observed_label=observed_label,
        )

        n = len(signal_a)
        sig_a = np.asarray(signal_a, dtype=np.float64)
        sig_b = np.asarray(signal_b, dtype=np.float64)
        sig_c = np.asarray(signal_c, dtype=np.float64)
        sig_d = np.asarray(signal_d, dtype=np.float64)
        benefit = np.asarray(expected_benefit, dtype=np.float64)
        cost = np.asarray(review_cost, dtype=np.float64)
        indices = np.arange(n) if sample_index is None else np.asarray(sample_index)
        labels = np.zeros(n, dtype=int) if observed_label is None else np.asarray(observed_label)

        # Step 3: Fuse signals
        error_score = self.fuse_signals(
            signal_a=sig_a,
            signal_b=sig_b,
            signal_c=sig_c,
            signal_d=sig_d,
            weights=weights,
        )

        # Step 4: Calculate Priority
        eps = self.epsilon if epsilon is None else epsilon
        priority_score = self.calculate_priority(benefit, cost, epsilon=eps)

        # Step 5 & Step 7: Create and format DataFrame
        rank_data = {
            "sample_index": indices,
            "observed_label": labels,
            "error_score": error_score,
            "expected_benefit": benefit,
            "review_cost": cost,
            "priority_score": priority_score,
            "signal_a": sig_a,
            "signal_b": sig_b,
            "signal_c": sig_c,
            "signal_d": sig_d,
        }
        if signal_e is not None:
            rank_data["signal_e"] = np.asarray(signal_e, dtype=np.float64)
        df_rank = pd.DataFrame(rank_data)

        # Sort descending by priority_score
        df_rank = df_rank.sort_values(by="priority_score", ascending=False).reset_index(
            drop=True
        )
        # Assign 1-based rank column
        df_rank.insert(0, "rank", np.arange(1, len(df_rank) + 1))

        # Step 6: Return Top-K if requested
        if top_k is not None:
            if top_k < 0:
                raise ValueError(f"top_k must be non-negative, got {top_k}")
            df_rank = df_rank.head(top_k).reset_index(drop=True)

        return df_rank

    def rank_candidates(
        self,
        X: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        signals_dict: Optional[Dict[str, np.ndarray]] = None,
        oof_probs: Optional[np.ndarray] = None,
        baseline_metrics: Optional[Dict[str, Any]] = None,
        top_k: Optional[int] = None,
        expected_benefit: Optional[np.ndarray] = None,
        review_cost: Optional[np.ndarray] = None,
        sample_index: Optional[np.ndarray] = None,
        epsilon: Optional[float] = None,
        weights: Optional[Dict[str, float]] = None,
    ) -> pd.DataFrame:
        """
        Produce the prioritized Top-K human review queue.
        Supports both pipeline invocation (with X, y, signals_dict) and direct ranking.

        Priority_i = Benefit_i / (Cost_i + epsilon)

        Returns:
            DataFrame sorted descending by priority score.
        """
        if signals_dict is None:
            raise ValueError("signals_dict must be provided to rank_candidates.")

        sig_a = signals_dict.get("signal_a", signals_dict.get("uncertainty"))
        sig_b = signals_dict.get("signal_b", signals_dict.get("neighborhood"))
        sig_c = signals_dict.get("signal_c", signals_dict.get("disagreement", signals_dict.get("ensemble")))
        sig_d = signals_dict.get("signal_d", signals_dict.get("outlierness"))

        if sig_a is None or sig_b is None or sig_c is None or sig_d is None:
            raise ValueError(
                "signals_dict must contain all four signals (signal_a, signal_b, signal_c, signal_d)."
            )

        n_samples = len(sig_a)
        labels = y if y is not None else np.zeros(n_samples, dtype=int)
        indices = sample_index if sample_index is not None else np.arange(n_samples)

        # Compute or use expected benefit
        if expected_benefit is not None:
            benefits = expected_benefit
        elif oof_probs is not None and X is not None and y is not None:
            benefits = self.benefit_model.compute_expected_benefit(
                X=X,
                y=y,
                oof_probs=oof_probs,
                signals_dict=signals_dict,
                baseline_metrics=baseline_metrics,
            )
        else:
            fused_temp = self.fuse_signals(signals_dict, weights=weights)
            benefits = self.benefit_model.compute_benefit(p_wrong=fused_temp)

        # Compute or use review cost
        if review_cost is not None:
            costs = review_cost
        elif X is not None and y is not None:
            costs = self.cost_estimator.compute_cost(X=X, y=y)
        else:
            costs = np.ones(n_samples, dtype=np.float64)

        sig_e = signals_dict.get("signal_e", signals_dict.get("conflict", None)) if signals_dict else None

        return self.rank(
            signal_a=sig_a,
            signal_b=sig_b,
            signal_c=sig_c,
            signal_d=sig_d,
            expected_benefit=benefits,
            review_cost=costs,
            sample_index=indices,
            observed_label=labels,
            top_k=top_k,
            weights=weights,
            epsilon=epsilon,
            signal_e=sig_e,
        )


def fuse_scores(
    signal_a: np.ndarray,
    signal_b: np.ndarray,
    signal_c: np.ndarray,
    signal_d: np.ndarray,
    weights: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    """
    Convenience function for linear signal score fusion:
    ErrorScore_i = w_a * signal_a + w_b * signal_b + w_c * signal_c + w_d * signal_d
    """
    engine = PriorityRankingEngine(weights=weights)
    return engine.fuse_signals(
        signal_a=signal_a,
        signal_b=signal_b,
        signal_c=signal_c,
        signal_d=signal_d,
        weights=weights,
    )


def calculate_priority(
    expected_benefit: np.ndarray,
    review_cost: np.ndarray,
    epsilon: float = 1e-8,
) -> np.ndarray:
    """
    Convenience function for calculating priority scores:
    Priority_i = ExpectedBenefit_i / (ReviewCost_i + epsilon)
    """
    engine = PriorityRankingEngine(epsilon=epsilon)
    return engine.calculate_priority(expected_benefit, review_cost, epsilon=epsilon)
