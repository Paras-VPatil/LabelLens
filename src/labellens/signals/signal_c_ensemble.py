"""
Signal C: Ensemble Disagreement (Owner: Paras).
Measures prediction disagreement across diverse model families (Tree, Linear, Boosting).
"""

from typing import Dict
import numpy as np
from labellens.signals.base import BaseSignal


class EnsembleDisagreementSignal(BaseSignal):
    """Measures epistemic disagreement among disparate model architectures."""

    @property
    def name(self) -> str:
        return "signal_c_ensemble"

    def compute(self, all_model_oof: Dict[str, np.ndarray], y: np.ndarray) -> np.ndarray:
        """Compute ensemble disagreement score vector S_C in [0, 1]^N.

        Args:
            all_model_oof: Mapping of model_name -> predicted probability array (N, C).
            y: Observed labels of shape (N,).

        Returns:
            Normalized ensemble disagreement vector of shape (N,).
        """
        model_names = list(all_model_oof.keys())
        if len(model_names) < 2:
            return np.zeros(len(y))

        # Stack predictions: shape (M, N, C)
        stacked_probs = np.array([all_model_oof[m] for m in model_names])

        # Compute predicted hard labels across models: shape (M, N)
        model_preds = np.argmax(stacked_probs, axis=2)

        # Disagreement rate: proportion of models that disagree with the consensus majority vote
        from scipy.stats import mode
        majority_vote, _ = mode(model_preds, axis=0, keepdims=False)

        disagreement_rate = (model_preds != majority_vote).mean(axis=0)

        # In addition, measure inter-model prediction variance
        prob_variance = np.mean(np.var(stacked_probs, axis=0), axis=1)

        # Fuse disagreement rate and variance
        combined = disagreement_rate + prob_variance

        return self.min_max_normalize(combined)
