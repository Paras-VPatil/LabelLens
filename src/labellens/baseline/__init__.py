"""
Baseline modeling package compatibility layer.
"""

from labellens.baseline.models import (
    build_logistic_regression,
    build_random_forest,
    build_xgboost,
    get_baseline_models,
    resolve_model_name,
)
from labellens.baseline.oof_estimator import (
    OutOfFoldEstimator,
    validate_oof_probabilities,
    compute_model_metrics,
)
from labellens.modeling.baseline import run_baseline

__all__ = [
    "build_logistic_regression",
    "build_random_forest",
    "build_xgboost",
    "get_baseline_models",
    "resolve_model_name",
    "OutOfFoldEstimator",
    "validate_oof_probabilities",
    "compute_model_metrics",
    "run_baseline",
]
