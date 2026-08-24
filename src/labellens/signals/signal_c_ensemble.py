"""
Signal C: Ensemble Disagreement (Owner: Paras - TASK-003).
Measures hard prediction disagreement and pairwise probability Total Variation (TV) distance across model families.
"""

from typing import Dict, Optional, List
from itertools import combinations
import numpy as np

from labellens.config.schema import DisagreementConfig
from labellens.signals.base import BaseSignal
from labellens.signals.signal_utils import validate_signal_vector


def compute_disagreement_signal(
    all_model_oof: Dict[str, np.ndarray],
    config: Optional[DisagreementConfig] = None,
) -> np.ndarray:
    """Functional interface to compute Signal C ensemble disagreement score vector.

    Args:
        all_model_oof: Mapping of model_name -> predicted probability array (N, C).
        config: Optional DisagreementConfig with component weights.

    Returns:
        Normalized ensemble disagreement score vector S_C in [0, 1]^N.
    """
    signal_obj = EnsembleDisagreementSignal(config=config)
    return signal_obj.compute(all_model_oof=all_model_oof)


class EnsembleDisagreementSignal(BaseSignal):
    """Measures epistemic disagreement among disparate model architectures."""

    def __init__(self, config: Optional[DisagreementConfig] = None):
        self.config = config or DisagreementConfig()

    @property
    def name(self) -> str:
        return "signal_c_ensemble"

    def compute_components(
        self,
        all_model_oof: Dict[str, np.ndarray],
        config: Optional[DisagreementConfig] = None,
    ) -> Dict[str, np.ndarray]:
        """Compute hard prediction disagreement (C1), pairwise probability TV distance (C2), and fused signal.

        Args:
            all_model_oof: Dict strictly mapping model names to (N, C) probability arrays.
            config: Optional override configuration.

        Returns:
            Dictionary mapping component names to arrays of shape (N,):
                - 'hard_disagreement' (C1): 1 - (max_vote / M)
                - 'pairwise_tv_distance' (C2): Mean pairwise Total Variation distance across models
                - 'signal_c': Fused disagreement score S_C in [0, 1]^N
        """
        cfg = config or self.config
        model_names = list(all_model_oof.keys())

        if not model_names:
            raise ValueError("all_model_oof dictionary is empty.")

        # Inspect dimensions from first model
        first_arr = all_model_oof[model_names[0]]
        if not isinstance(first_arr, np.ndarray) or first_arr.ndim != 2:
            raise ValueError(f"Expected 2D numpy arrays for model probabilities, got shape {getattr(first_arr, 'shape', type(first_arr))}")

        n_samples, n_classes = first_arr.shape

        for name in model_names:
            arr = all_model_oof[name]
            if arr.shape != (n_samples, n_classes):
                raise ValueError(f"Shape mismatch for model '{name}': expected ({n_samples}, {n_classes}), got {arr.shape}")

        # Edge case: single model -> zero disagreement
        if len(model_names) < 2:
            zeros = np.zeros(n_samples, dtype=np.float64)
            return {
                "hard_disagreement": zeros,
                "pairwise_tv_distance": zeros,
                "signal_c": zeros,
            }

        # 1. C1: Hard Prediction Disagreement
        # Stack hard predictions: shape (M, N)
        model_preds = np.array([np.argmax(all_model_oof[m], axis=1) for m in model_names])  # (M, N)
        m_count = len(model_names)

        # Count maximum agreement vote per sample
        max_votes = np.zeros(n_samples, dtype=np.float64)
        for i in range(n_samples):
            sample_preds = model_preds[:, i]
            # Max frequency of any predicted class
            _, counts = np.unique(sample_preds, return_counts=True)
            max_votes[i] = np.max(counts)

        c1 = 1.0 - (max_votes / float(m_count))
        c1 = np.clip(c1, 0.0, 1.0)

        # 2. C2: Pairwise Total Variation Distance
        # For each pair (j, k), TV = 0.5 * sum(|P_j - P_k|)
        pair_distances: List[np.ndarray] = []
        for m1, m2 in combinations(model_names, 2):
            p1 = np.clip(all_model_oof[m1], 0.0, 1.0)
            p2 = np.clip(all_model_oof[m2], 0.0, 1.0)
            tv_dist = 0.5 * np.sum(np.abs(p1 - p2), axis=1)
            pair_distances.append(tv_dist)

        c2 = np.mean(pair_distances, axis=0)
        c2 = np.clip(c2, 0.0, 1.0)

        # Weighted fusion
        w_hard = cfg.hard_weight
        w_prob = cfg.probability_weight
        w_total = w_hard + w_prob

        if w_total > 0:
            wh_norm, wp_norm = w_hard / w_total, w_prob / w_total
        else:
            wh_norm, wp_norm = 0.50, 0.50

        fused = wh_norm * c1 + wp_norm * c2
        signal_c = np.clip(fused, 0.0, 1.0)

        validate_signal_vector(signal_c, n_samples, "signal_c")

        return {
            "hard_disagreement": c1,
            "pairwise_tv_distance": c2,
            "signal_c": signal_c,
        }

    def compute(
        self,
        all_model_oof: Dict[str, np.ndarray],
        y: Optional[np.ndarray] = None,
        config: Optional[DisagreementConfig] = None,
        **kwargs,
    ) -> np.ndarray:
        """Compute fused ensemble disagreement score vector S_C in [0, 1]^N.

        Args:
            all_model_oof: Mapping of model_name -> predicted probability array (N, C).
            y: Optional observed labels (unused, accepted for signature compatibility).
            config: Optional DisagreementConfig override.

        Returns:
            Normalized disagreement score vector S_C in [0, 1]^N.
        """
        components = self.compute_components(all_model_oof=all_model_oof, config=config)
        return components["signal_c"]
