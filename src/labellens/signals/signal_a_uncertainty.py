"""
Signal A: Model Uncertainty & Confidence (Owner: Paras - TASK-003).
Computes observed-label uncertainty, normalized Shannon entropy, and margin uncertainty from OOF probabilities.
"""

from typing import Dict, Optional, Union
import numpy as np

from labellens.config.schema import UncertaintyConfig
from labellens.signals.base import BaseSignal
from labellens.signals.signal_utils import validate_signal_vector


def compute_uncertainty_signal(
    probs: np.ndarray,
    y: np.ndarray,
    config: Optional[UncertaintyConfig] = None,
) -> np.ndarray:
    """Functional interface to compute Signal A uncertainty score vector.

    Args:
        probs: Out-of-fold predicted class probability matrix P(Y|X) of shape (N, C).
        y: Observed class label array of shape (N,).
        config: Optional UncertaintyConfig with component weights and numerical epsilon.

    Returns:
        Normalized uncertainty score vector S_A in [0, 1]^N.
    """
    signal_obj = UncertaintySignal(config=config)
    return signal_obj.compute(probs=probs, y=y)


class UncertaintySignal(BaseSignal):
    """Measures model prediction uncertainty on given instance labels."""

    def __init__(self, config: Optional[UncertaintyConfig] = None):
        self.config = config or UncertaintyConfig()

    @property
    def name(self) -> str:
        return "signal_a_uncertainty"

    def compute_components(
        self,
        probs: np.ndarray,
        y: np.ndarray,
        config: Optional[UncertaintyConfig] = None,
    ) -> Dict[str, np.ndarray]:
        """Compute individual uncertainty sub-components (A1, A2, A3) and the fused signal.

        Args:
            probs: Out-of-fold predicted class probabilities of shape (N, C).
            y: Observed class labels of shape (N,).
            config: Optional override configuration.

        Returns:
            Dictionary mapping component names to arrays of shape (N,):
                - 'observed_label_uncertainty' (A1): 1 - P(Y = y_i | x_i)
                - 'normalized_entropy' (A2): -sum(p * log(p)) / log(C)
                - 'margin_uncertainty' (A3): 1 - (p_top - p_second)
                - 'signal_a': Fused weighted uncertainty score S_A in [0, 1]^N
        """
        cfg = config or self.config
        y_arr = np.asarray(y, dtype=np.int64).ravel()
        n_samples = len(y_arr)

        if not isinstance(probs, np.ndarray) or probs.ndim != 2:
            raise ValueError(f"Expected 2D numpy array for probs, got shape {getattr(probs, 'shape', type(probs))}")

        if probs.shape[0] != n_samples:
            raise ValueError(f"Dimension mismatch: probs has {probs.shape[0]} rows, y has {n_samples} elements.")

        n_classes = probs.shape[1]
        eps = cfg.eps

        # 1. A1: Observed-label uncertainty = 1.0 - P(Y = y_i | x_i)
        # Bounded probability lookup with clipping
        probs_bounded = np.clip(probs, 0.0, 1.0)
        p_observed = probs_bounded[np.arange(n_samples), y_arr]
        a1 = 1.0 - p_observed

        # 2. A2: Normalized Shannon Entropy = -sum(p * log(p + eps)) / log(C)
        probs_for_entropy = np.clip(probs_bounded, eps, 1.0)
        entropy_raw = -np.sum(probs_for_entropy * np.log(probs_for_entropy), axis=1)
        if n_classes > 1:
            max_entropy = np.log(n_classes)
            a2 = entropy_raw / max_entropy
        else:
            a2 = np.zeros(n_samples, dtype=np.float64)
        a2 = np.clip(a2, 0.0, 1.0)

        # 3. A3: Margin Uncertainty = 1.0 - (p_top - p_second)
        sorted_probs = np.sort(probs_bounded, axis=1)
        if n_classes >= 2:
            margin = sorted_probs[:, -1] - sorted_probs[:, -2]
        else:
            margin = np.ones(n_samples, dtype=np.float64)
        a3 = 1.0 - margin
        a3 = np.clip(a3, 0.0, 1.0)

        # Weighted fusion
        w1 = cfg.observed_label_weight
        w2 = cfg.entropy_weight
        w3 = cfg.margin_weight
        w_total = w1 + w2 + w3

        if w_total > 0:
            w1_norm, w2_norm, w3_norm = w1 / w_total, w2 / w_total, w3 / w_total
        else:
            w1_norm, w2_norm, w3_norm = 0.50, 0.25, 0.25

        fused = w1_norm * a1 + w2_norm * a2 + w3_norm * a3
        signal_a = np.clip(fused, 0.0, 1.0)

        validate_signal_vector(signal_a, n_samples, "signal_a")

        return {
            "observed_label_uncertainty": a1,
            "normalized_entropy": a2,
            "margin_uncertainty": a3,
            "signal_a": signal_a,
        }

    def compute(
        self,
        probs: np.ndarray,
        y: np.ndarray,
        config: Optional[UncertaintyConfig] = None,
        **kwargs,
    ) -> np.ndarray:
        """Compute fused uncertainty score vector S_A in [0, 1]^N.

        Args:
            probs: Out-of-fold predicted class probabilities P(Y|X) of shape (N, C).
            y: Observed class labels of shape (N,).
            config: Optional UncertaintyConfig override.

        Returns:
            Normalized uncertainty score vector S_A in [0, 1]^N.
        """
        components = self.compute_components(probs=probs, y=y, config=config)
        return components["signal_a"]
