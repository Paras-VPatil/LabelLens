"""
Expected Correction Benefit Model (Owner: Samruddhi).
Formulates Expected Benefit = P(wrong) * delta_val (estimated model improvement on validation set).
"""

from typing import Dict
import numpy as np


class ExpectedBenefitModel:
    """Estimates the potential downstream accuracy/F1 recovery from correcting sample i."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def compute_benefit(
        self,
        p_wrong: np.ndarray,
        sample_influence_weights: np.ndarray = None,
    ) -> np.ndarray:
        """Compute Expected Correction Benefit vector B in R^N.

        Args:
            p_wrong: Probability/confidence that instance label is wrong in [0, 1]^N.
            sample_influence_weights: Relative gradient influence / class rarity weight delta_val.

        Returns:
            Benefit score vector B of shape (N,).
        """
        n_samples = len(p_wrong)
        if sample_influence_weights is None:
            # Default uniform validation impact delta_val
            delta_val = np.ones(n_samples)
        else:
            delta_val = sample_influence_weights

        # Expected Benefit = P(wrong) * delta_val
        benefit = p_wrong * (delta_val ** self.alpha)
        return benefit
