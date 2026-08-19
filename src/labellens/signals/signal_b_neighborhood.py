"""
Signal B: Neighborhood Disagreement in Feature Space (Owner: Sarthak).
Constructs a k-NN graph and computes the fraction of nearest neighbors with mismatched labels.
"""

import numpy as np
from sklearn.neighbors import NearestNeighbors
from labellens.signals.base import BaseSignal


class NeighborhoodDisagreementSignal(BaseSignal):
    """Measures geometric contradiction between an instance label and its topological neighbors."""

    def __init__(self, n_neighbors: int = 15, metric: str = "minkowski", p: int = 2):
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.p = p

    @property
    def name(self) -> str:
        return "signal_b_neighborhood"

    def compute(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute neighborhood mismatch score vector S_B in [0, 1]^N.

        Args:
            X: Standardized feature matrix of shape (N, D).
            y: Observed labels of shape (N,).

        Returns:
            Normalized neighborhood disagreement vector of shape (N,).
        """
        n_samples = len(y)
        k = min(self.n_neighbors + 1, n_samples)

        nn = NearestNeighbors(n_neighbors=k, metric=self.metric, p=self.p)
        nn.fit(X)

        # Find indices of k nearest neighbors (including self as 1st)
        indices = nn.kneighbors(X, return_distance=False)

        # Exclude self at index 0
        neighbor_indices = indices[:, 1:]

        # Check label disagreement across neighbors
        neighbor_labels = y[neighbor_indices]
        mismatches = (neighbor_labels != y[:, np.newaxis]).mean(axis=1)

        return self.min_max_normalize(mismatches)
