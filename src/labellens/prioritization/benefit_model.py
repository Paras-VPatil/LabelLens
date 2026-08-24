"""
Expected Correction Benefit Model (Owner: Samruddhi).
TASK 3.1: Formulates Expected Benefit B_i = P(wrong_i) * Impact_i.
Combines detection signals (A, B, C, D) for error probability estimation
and evaluates sample importance via loss/residual deficit and normalized class rarity.
"""

from typing import Dict, Optional, Any
import numpy as np


class ExpectedBenefitModel:
    """Estimates the potential downstream accuracy/F1 recovery from correcting sample i.
    
    Mathematical Formulation:
        1. P(wrong_i) = clip(w_A * S_A,i + w_B * S_B,i + w_C * S_C,i + w_D * S_D,i, 0, 1)
        2. Loss Deficit L_i = 1 - P(y_i | x_i) from out-of-fold probabilities
        3. Class Rarity R_i = N / (K * N_{y_i}), normalized to R'_i in [0, 1]
        4. Impact_i = normalize_01(L_i * R'_i) in [0, 1]
        5. Expected Benefit B_i = P(wrong_i) * Impact_i in [0, 1]
    """

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        alpha: float = 1.0,
        eps: float = 1e-12,
    ):
        """Initialize ExpectedBenefitModel.

        Args:
            weights: Optional custom weights for signals A, B, C, D. Defaults to equal 0.25 weights.
            alpha: Exponent parameter for scaling influence weights in compute_benefit.
            eps: Epsilon parameter for numerical stability.
        """
        self.weights = weights or {
            "signal_a": 0.25,
            "signal_b": 0.25,
            "signal_c": 0.25,
            "signal_d": 0.25,
        }
        self.alpha = alpha
        self.eps = eps

        # Cached outputs from last computation for analysis and handoff
        self.last_p_wrong: Optional[np.ndarray] = None
        self.last_impact: Optional[np.ndarray] = None
        self.last_benefit: Optional[np.ndarray] = None

    def estimate_p_wrong(
        self,
        signals_dict: Dict[str, np.ndarray],
        weights: Optional[Dict[str, float]] = None,
    ) -> np.ndarray:
        """Estimate probability-like error score P(wrong_i) in [0, 1] from Signals A, B, C, D.

        Args:
            signals_dict: Dictionary containing 'signal_a', 'signal_b', 'signal_c', 'signal_d'.
            weights: Optional custom weights overriding default equal weights.

        Returns:
            np.ndarray of shape (N,) with values in [0, 1].
        """
        if not signals_dict:
            raise ValueError("signals_dict cannot be empty.")

        first_arr = next(iter(signals_dict.values()))
        n_samples = len(first_arr)

        used_weights = weights or self.weights
        total_weight = sum(used_weights.values())
        if total_weight <= 0:
            raise ValueError("Sum of signal weights must be positive.")

        p_wrong = np.zeros(n_samples, dtype=np.float64)

        for sig_name, w in used_weights.items():
            if sig_name in signals_dict:
                arr = np.asarray(signals_dict[sig_name], dtype=np.float64)
                if arr.shape[0] != n_samples:
                    raise ValueError(
                        f"Signal '{sig_name}' shape {arr.shape} does not match expected ({n_samples},)."
                    )
                p_wrong += (w / total_weight) * arr

        p_wrong = np.nan_to_num(p_wrong, nan=0.0, posinf=1.0, neginf=0.0)
        p_wrong = np.clip(p_wrong, 0.0, 1.0)
        self.last_p_wrong = p_wrong
        return p_wrong

    def estimate_sample_importance(
        self,
        y: np.ndarray,
        oof_probs: np.ndarray,
        X: Optional[np.ndarray] = None,
        baseline_metrics: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        """Estimate sample importance / validation impact Impact_i in [0, 1].

        Combines:
            - Loss / residual deficit: L_i = 1 - P(y_i | x_i)
            - Class rarity: R_i = N / (K * N_{y_i}), normalized to [0, 1]
            - Impact_i = normalize(L_i * R'_i)

        Args:
            y: Observed target labels of shape (N,).
            oof_probs: Out-of-fold predicted class probabilities of shape (N, K).
            X: Optional standardized feature matrix of shape (N, D).
            baseline_metrics: Optional baseline validation metrics dictionary.

        Returns:
            np.ndarray of shape (N,) with values in [0, 1].
        """
        y_arr = np.asarray(y, dtype=np.int64)
        n_samples = len(y_arr)
        oof_arr = np.asarray(oof_probs, dtype=np.float64)

        if oof_arr.ndim != 2 or oof_arr.shape[0] != n_samples:
            raise ValueError(
                f"oof_probs shape {oof_arr.shape} incompatible with y of length {n_samples}."
            )

        n_classes = oof_arr.shape[1]

        # 1. Loss / Residual Deficit L_i = 1 - P(y_i | x_i)
        # Ensure y indices are valid class indices
        valid_indices = np.clip(y_arr, 0, n_classes - 1)
        observed_probs = oof_arr[np.arange(n_samples), valid_indices]
        loss_deficit = 1.0 - observed_probs
        loss_deficit = np.nan_to_num(loss_deficit, nan=0.0, posinf=1.0, neginf=0.0)
        loss_deficit = np.clip(loss_deficit, 0.0, 1.0)

        # 2. Class Rarity R_i = N / (K * N_{y_i})
        unique_classes, class_counts = np.unique(y_arr, return_counts=True)
        count_dict = dict(zip(unique_classes, class_counts))
        k_classes = max(len(unique_classes), 1)

        raw_rarity = np.zeros(n_samples, dtype=np.float64)
        for i, label in enumerate(y_arr):
            n_c = count_dict.get(label, 1)
            raw_rarity[i] = n_samples / (k_classes * n_c)

        max_rarity = np.max(raw_rarity)
        if max_rarity > 0:
            norm_rarity = raw_rarity / max_rarity
        else:
            norm_rarity = np.ones(n_samples, dtype=np.float64)

        norm_rarity = np.clip(norm_rarity, 0.0, 1.0)

        # 3. Combine Loss Deficit and Normalized Rarity: Impact_i = Normalize(L_i * R'_i)
        raw_impact = loss_deficit * norm_rarity

        min_val = np.min(raw_impact)
        max_val = np.max(raw_impact)

        if max_val > min_val:
            impact = (raw_impact - min_val) / (max_val - min_val)
        else:
            impact = np.clip(raw_impact, 0.0, 1.0)

        impact = np.nan_to_num(impact, nan=0.0, posinf=1.0, neginf=0.0)
        impact = np.clip(impact, 0.0, 1.0)
        self.last_impact = impact
        return impact

    def compute_expected_benefit(
        self,
        X: Optional[np.ndarray],
        y: np.ndarray,
        oof_probs: np.ndarray,
        signals_dict: Dict[str, np.ndarray],
        baseline_metrics: Optional[Dict[str, Any]] = None,
        weights: Optional[Dict[str, float]] = None,
    ) -> np.ndarray:
        """Compute Expected Correction Benefit vector B_i = P(wrong_i) * Impact_i in [0, 1]^N.

        Args:
            X: Feature matrix of shape (N, D), or None.
            y: Target label vector of shape (N,).
            oof_probs: Out-of-fold predicted class probabilities of shape (N, K).
            signals_dict: Dict containing Signals A, B, C, D arrays of shape (N,).
            baseline_metrics: Optional baseline model performance metrics dictionary.
            weights: Optional custom signal fusion weights.

        Returns:
            np.ndarray of shape (N,) containing Expected Benefit scores bounded in [0, 1].
        """
        p_wrong = self.estimate_p_wrong(signals_dict=signals_dict, weights=weights)
        impact = self.estimate_sample_importance(
            y=y, oof_probs=oof_probs, X=X, baseline_metrics=baseline_metrics
        )

        # Core formulation: B_i = P(wrong_i) * Impact_i
        benefit = p_wrong * impact

        # Validate output contract
        benefit = np.nan_to_num(benefit, nan=0.0, posinf=1.0, neginf=0.0)
        benefit = np.clip(benefit, 0.0, 1.0)
        self.last_benefit = benefit
        return benefit

    def compute_benefit(
        self,
        p_wrong: np.ndarray,
        sample_influence_weights: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute Expected Correction Benefit vector B for legacy/direct callers.

        Args:
            p_wrong: Probability/confidence that instance label is wrong in [0, 1]^N.
            sample_influence_weights: Relative gradient influence / class rarity weight delta_val.

        Returns:
            Benefit score vector B of shape (N,) bounded in [0, 1].
        """
        p_wrong_arr = np.asarray(p_wrong, dtype=np.float64)
        n_samples = len(p_wrong_arr)

        if sample_influence_weights is None:
            delta_val = np.ones(n_samples, dtype=np.float64)
        else:
            delta_val = np.asarray(sample_influence_weights, dtype=np.float64)
            # Normalize influence weights to [0, 1] if not already
            max_w = np.max(delta_val)
            if max_w > 1.0:
                delta_val = delta_val / max_w

        benefit = p_wrong_arr * (delta_val ** self.alpha)
        benefit = np.nan_to_num(benefit, nan=0.0, posinf=1.0, neginf=0.0)
        benefit = np.clip(benefit, 0.0, 1.0)
        self.last_benefit = benefit
        return benefit
