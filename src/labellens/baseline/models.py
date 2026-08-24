"""
Baseline model factory compatibility layer.
Redirects to labellens.modeling.models.
"""

from labellens.modeling.models import (
    build_logistic_regression,
    build_random_forest,
    build_xgboost,
    get_baseline_models,
    resolve_model_name,
)

__all__ = [
    "build_logistic_regression",
    "build_random_forest",
    "build_xgboost",
    "get_baseline_models",
    "resolve_model_name",
]
