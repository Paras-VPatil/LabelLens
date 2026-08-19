"""
Signal A: Model Uncertainty & Confidence (Owner: Paras).
Computes Shannon entropy, margin between top-2 predicted classes, and observed label confidence.
"""

import numpy as np
from scipy.stats import entropy
from labellens.signals.base import BaseSignal


class UncertaintySignal(BaseSignal):
    """Measures model prediction uncertainty on given instance labels."""

    @property
    def name(self) -> str:
        return "signal_a_uncertainty"

    def compute(
        self, probs: np.ndarray, y: np.ndarray, metric: str = "label_loss"
    ) -> np.ndarray:
        """Compute uncertainty score vector S_A in [0, 1]^N.

        Args:
            probs: Out-of-fold predicted class probabilities P(Y|X) of shape (N, C).
            y: Observed class labels of shape (N,).
            metric: Calculation method ('label_loss', 'entropy', 'margin').

        Returns:
            Normalized uncertainty score vector of shape (N,).
        """
        n_samples = len(y)
        probs_clipped = np.clip(probs, 1e-12, 1.0)

        if metric == "label_loss":
            # Probability assigned to the observed label: P(Y = y_i | x_i)
            # High error score when observed label probability is low
            p_given = probs_clipped[np.arange(n_samples), y]
            scores = 1.0 - p_given

        elif metric == "entropy":
            # Shannon Entropy
            scores = entropy(probs_clipped, axis=1)

        elif metric == "margin":
            # Difference between top 2 predicted probabilities (inverted so high = ambiguous)
            sorted_probs = np.sort(probs, axis=1)
            margin = sorted_probs[:, -1] - sorted_probs[:, -2]
            scores = 1.0 - margin

        else:
            raise ValueError(f"Unknown metric '{metric}' for uncertainty signal.")

        return self.min_max_normalize(scores)
