"""
Baseline model factory for multi-family classification (Owner: Paras - TASK-002).
Builds Logistic Regression, Random Forest, and XGBoost baseline classifiers.
"""

from typing import Dict, Any, Optional
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb


# Canonical alias mapping for backward compatibility
MODEL_ALIASES = {
    "logistic_regression": "lr",
    "lr": "lr",
    "random_forest": "rf",
    "rf": "rf",
    "xgboost": "xgb",
    "xgb": "xgb",
}


def resolve_model_name(name: str) -> str:
    """Resolve a model name alias to its canonical key ('lr', 'rf', 'xgb')."""
    normalized = name.strip().lower()
    if normalized in MODEL_ALIASES:
        return MODEL_ALIASES[normalized]
    return normalized


def build_logistic_regression(
    random_state: int = 42,
    max_iter: int = 1000,
    **kwargs
) -> LogisticRegression:
    """Build a baseline Logistic Regression classifier."""
    params = {
        "max_iter": max_iter,
        "random_state": random_state,
    }
    params.update(kwargs)
    return LogisticRegression(**params)


def build_random_forest(
    random_state: int = 42,
    n_estimators: int = 200,
    n_jobs: int = -1,
    **kwargs
) -> RandomForestClassifier:
    """Build a baseline Random Forest classifier."""
    params = {
        "n_estimators": n_estimators,
        "random_state": random_state,
        "n_jobs": n_jobs,
    }
    params.update(kwargs)
    return RandomForestClassifier(**params)


def build_xgboost(
    random_state: int = 42,
    n_estimators: int = 100,
    learning_rate: float = 0.1,
    max_depth: int = 5,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    eval_metric: str = "logloss",
    **kwargs
) -> xgb.XGBClassifier:
    """Build a baseline XGBoost classifier."""
    params = {
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "max_depth": max_depth,
        "subsample": subsample,
        "colsample_bytree": colsample_bytree,
        "eval_metric": eval_metric,
        "random_state": random_state,
    }
    params.update(kwargs)
    return xgb.XGBClassifier(**params)


def get_baseline_models(random_state: int = 42, **kwargs) -> Dict[str, Any]:
    """Return dictionary of baseline classifiers matching the frozen contract.
    
    Keys are strictly: ['lr', 'rf', 'xgb'].
    """
    lr_kwargs = kwargs.get("lr", kwargs.get("logistic_regression", {}))
    rf_kwargs = kwargs.get("rf", kwargs.get("random_forest", {}))
    xgb_kwargs = kwargs.get("xgb", kwargs.get("xgboost", {}))

    return {
        "lr": build_logistic_regression(random_state=random_state, **lr_kwargs),
        "rf": build_random_forest(random_state=random_state, **rf_kwargs),
        "xgb": build_xgboost(random_state=random_state, **xgb_kwargs),
    }
