"""
Out-Of-Fold (OOF) Probability Estimator compatibility layer.
Redirects to labellens.modeling.oof.OutOfFoldEstimator.
"""

from labellens.modeling.oof import (
    OutOfFoldEstimator,
    validate_oof_probabilities,
    compute_model_metrics,
)

__all__ = [
    "OutOfFoldEstimator",
    "validate_oof_probabilities",
    "compute_model_metrics",
]
