"""
Signal D: Outlierness in Feature Space (Owner: Samruddhi).
Implements Isolation Forest and Local Outlier Factor (LOF) to compute feature-space sample anomaly score.
"""

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from labellens.signals.base import BaseSignal


class OutliernessSignal(BaseSignal):
    """Measures geometric density and feature-space anomaly score."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    @property
    def name(self) -> str:
        return "signal_d_outlierness"

    def compute(self, X: np.ndarray) -> np.ndarray:
        """Compute feature-space outlierness score vector S_D in [0, 1]^N.

        Args:
            X: Standardized feature matrix of shape (N, D).

        Returns:
            Normalized outlierness score vector of shape (N,).
        """
        # Isolation Forest anomaly score (lower means more anomalous, so we invert)
        iso = IsolationForest(contamination="auto", random_state=self.random_state)
        iso.fit(X)
        iso_scores = -iso.score_samples(X)  # Higher is more anomalous

        # Local Outlier Factor
        lof = LocalOutlierFactor(n_neighbors=20, novelty=False)
        lof.fit_predict(X)
        lof_scores = -lof.negative_outlier_factor_  # Higher is more anomalous

        # Normalize and combine both signals
        iso_norm = self.min_max_normalize(iso_scores)
        lof_norm = self.min_max_normalize(lof_scores)

        combined = 0.5 * iso_norm + 0.5 * lof_norm
        return self.min_max_normalize(combined)
