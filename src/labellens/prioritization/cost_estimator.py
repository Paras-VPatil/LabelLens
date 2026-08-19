"""
Review Cost Estimation Heuristic (Owner: Sarthak).
Computes human review difficulty based on class-distance metric, boundary ambiguity & sample density.
"""

from typing import Dict, Any
import numpy as np
from sklearn.metrics.pairwise import euclidean_distances


class ReviewCostEstimator:
    """Estimates human cognitive review cost C_i based on geometric proximity to decision boundary."""

    def __init__(self, metric: str = "euclidean", epsilon: float = 1e-4):
        self.metric = metric
        self.epsilon = epsilon

    def compute_cost(
        self,
        X: np.ndarray,
        y: np.ndarray,
        profiling_info: Dict[str, Any] = None,
    ) -> np.ndarray:
        """Compute estimated review cost C in R^N.

        Samples near ambiguous decision boundaries or in sparse regions require higher cognitive effort.

        Args:
            X: Standardized feature matrix (N, D).
            y: Labels (N,).
            profiling_info: Metadata dictionary from ingestion profiling.

        Returns:
            Cost vector C of shape (N,), where C_i >= 1.0.
        """
        unique_classes = np.unique(y)
        class_centroids = {c: np.mean(X[y == c], axis=0) for c in unique_classes}

        costs = np.zeros(len(y))

        for idx, (x_i, label) in enumerate(zip(X, y)):
            # Distance to same-class centroid
            dist_own = np.linalg.norm(x_i - class_centroids[label])

            # Distance to closest other-class centroid
            dist_other = min(
                np.linalg.norm(x_i - class_centroids[c])
                for c in unique_classes
                if c != label
            )

            # Boundary ambiguity: ratio of own-distance to other-distance
            boundary_difficulty = (dist_own + self.epsilon) / (dist_other + self.epsilon)
            costs[idx] = 1.0 + np.log1p(boundary_difficulty)

        return costs
