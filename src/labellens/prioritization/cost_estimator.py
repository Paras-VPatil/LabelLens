"""
Review Cost Estimation Wrapper.
Delegates to labellens.scoring.review_cost.compute_review_cost for classification,
and provides unit review cost baseline for continuous regression.
"""

from typing import Any, Dict, Optional
import numpy as np
from labellens.scoring.review_cost import compute_review_cost


class ReviewCostEstimator:
    """Estimates human cognitive review cost C_i based on geometric boundary ambiguity and class complexity."""

    def __init__(
        self,
        metric: str = "euclidean",
        epsilon: float = 1e-6,
        ambiguity_weight: float = 0.7,
        class_complexity_weight: float = 0.3,
    ):
        self.metric = metric
        self.epsilon = epsilon
        self.ambiguity_weight = ambiguity_weight
        self.class_complexity_weight = class_complexity_weight

    def compute_cost(
        self,
        X: np.ndarray,
        y: np.ndarray,
        profiling_info: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        """Compute estimated review cost vector C of shape (N,).

        Args:
            X: Standardized feature matrix (N, D).
            y: Labels (N,).
            profiling_info: Metadata dictionary from ingestion profiling.

        Returns:
            Positive cost vector C of shape (N,) with float64 dtype.
        """
        if not np.issubdtype(y.dtype, np.integer):
            # For continuous regression targets without discrete classes,
            # assign a normalized positive unit review cost baseline
            return np.ones(len(y), dtype=np.float64)

        costs, _ = compute_review_cost(
            X,
            y,
            metadata=profiling_info,
            ambiguity_weight=self.ambiguity_weight,
            class_complexity_weight=self.class_complexity_weight,
            epsilon=self.epsilon,
        )
        return costs
