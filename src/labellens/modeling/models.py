"""
Baseline model factory for multi-family classification and regression.
Builds Logistic Regression / Ridge, Random Forest, XGBoost, and LightGBM models.
"""

from typing import Dict, Any, Optional
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import xgboost as xgb
import lightgbm as lgb


# Canonical alias mapping for backward compatibility
MODEL_ALIASES = {
    "logistic_regression": "lr",
    "lr": "lr",
    "random_forest": "rf",
    "rf": "rf",
    "xgboost": "xgb",
    "xgb": "xgb",
    "lightgbm": "lgb",
    "lgb": "lgb",
    "ridge": "ridge",
    "ridge_regression": "ridge",
}


def resolve_model_name(name: str) -> str:
    """Resolve a model name alias to its canonical key ('lr', 'rf', 'xgb', 'lgb', 'ridge')."""
    normalized = name.strip().lower()
    if normalized in MODEL_ALIASES:
        return MODEL_ALIASES[normalized]
    return normalized


def build_logistic_regression(
    random_state: int = 42,
    max_iter: int = 1000,
    class_weight: Optional[str] = "balanced",
    **kwargs
) -> LogisticRegression:
    """Build a baseline Logistic Regression classifier with class imbalance handling."""
    params = {
        "max_iter": max_iter,
        "random_state": random_state,
        "class_weight": class_weight,
    }
    params.update(kwargs)
    return LogisticRegression(**params)


def build_random_forest(
    random_state: int = 42,
    n_estimators: int = 200,
    n_jobs: int = 1,
    class_weight: Optional[str] = "balanced",
    **kwargs
) -> RandomForestClassifier:
    """Build a baseline Random Forest classifier."""
    params = {
        "n_estimators": n_estimators,
        "random_state": random_state,
        "n_jobs": n_jobs,
        "class_weight": class_weight,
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
    n_jobs: int = 1,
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
        "n_jobs": n_jobs,
    }
    params.update(kwargs)
    return xgb.XGBClassifier(**params)


def build_lightgbm(
    random_state: int = 42,
    n_estimators: int = 100,
    learning_rate: float = 0.1,
    n_jobs: int = 1,
    class_weight: Optional[str] = "balanced",
    **kwargs
) -> lgb.LGBMClassifier:
    """Build a baseline LightGBM classifier."""
    params = {
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "random_state": random_state,
        "n_jobs": n_jobs,
        "verbose": -1,
        "class_weight": class_weight,
    }
    params.update(kwargs)
    return lgb.LGBMClassifier(**params)


def get_baseline_models(random_state: int = 42, include_lgbm: bool = False, **kwargs) -> Dict[str, Any]:
    """Return dictionary of baseline classifiers matching the frozen contract.
    
    Keys are strictly: ['lr', 'rf', 'xgb'] by default, plus optional 'lgb'.
    """
    lr_kwargs = kwargs.get("lr", kwargs.get("logistic_regression", {}))
    rf_kwargs = kwargs.get("rf", kwargs.get("random_forest", {}))
    xgb_kwargs = kwargs.get("xgb", kwargs.get("xgboost", {}))

    models = {
        "lr": build_logistic_regression(random_state=random_state, **lr_kwargs),
        "rf": build_random_forest(random_state=random_state, **rf_kwargs),
        "xgb": build_xgboost(random_state=random_state, **xgb_kwargs),
    }
    if include_lgbm:
        lgb_kwargs = kwargs.get("lgb", kwargs.get("lightgbm", {}))
        models["lgb"] = build_lightgbm(random_state=random_state, **lgb_kwargs)

    return models


# --- Baseline Regressors ---

def build_ridge(
    random_state: int = 42,
    alpha: float = 1.0,
    **kwargs
) -> Ridge:
    """Build a baseline Ridge linear regressor."""
    params = {
        "alpha": alpha,
        "random_state": random_state,
    }
    params.update(kwargs)
    return Ridge(**params)


def build_random_forest_regressor(
    random_state: int = 42,
    n_estimators: int = 150,
    n_jobs: int = 1,
    **kwargs
) -> RandomForestRegressor:
    """Build a baseline Random Forest regressor."""
    params = {
        "n_estimators": n_estimators,
        "random_state": random_state,
        "n_jobs": n_jobs,
    }
    params.update(kwargs)
    return RandomForestRegressor(**params)


def build_xgboost_regressor(
    random_state: int = 42,
    n_estimators: int = 100,
    learning_rate: float = 0.1,
    max_depth: int = 5,
    n_jobs: int = 1,
    **kwargs
) -> xgb.XGBRegressor:
    """Build a baseline XGBoost regressor."""
    params = {
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "max_depth": max_depth,
        "random_state": random_state,
        "n_jobs": n_jobs,
    }
    params.update(kwargs)
    return xgb.XGBRegressor(**params)


def build_lightgbm_regressor(
    random_state: int = 42,
    n_estimators: int = 100,
    learning_rate: float = 0.1,
    n_jobs: int = 1,
    **kwargs
) -> lgb.LGBMRegressor:
    """Build a baseline LightGBM regressor."""
    params = {
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "random_state": random_state,
        "n_jobs": n_jobs,
        "verbose": -1,
    }
    params.update(kwargs)
    return lgb.LGBMRegressor(**params)


def get_baseline_regressors(random_state: int = 42, **kwargs) -> Dict[str, Any]:
    """Return dictionary of baseline regressors: ['ridge', 'rf', 'xgb']."""
    ridge_kwargs = kwargs.get("ridge", {})
    rf_kwargs = kwargs.get("rf", {})
    xgb_kwargs = kwargs.get("xgb", {})

    return {
        "ridge": build_ridge(random_state=random_state, **ridge_kwargs),
        "rf": build_random_forest_regressor(random_state=random_state, **rf_kwargs),
        "xgb": build_xgboost_regressor(random_state=random_state, **xgb_kwargs),
    }
