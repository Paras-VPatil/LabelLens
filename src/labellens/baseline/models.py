"""
Baseline model factory for multi-family classification.
"""

from typing import Dict, Any
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
import xgboost as xgb


def get_baseline_models(random_state: int = 42) -> Dict[str, Any]:
    """Return dictionary of diverse baseline classifiers."""
    models = {
        "logistic_regression": LogisticRegression(
            max_iter=1000, random_state=random_state
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100, n_jobs=-1, random_state=random_state
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=100, n_jobs=-1, random_state=random_state
        ),
        "xgboost": xgb.XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            eval_metric="logloss",
            random_state=random_state,
        ),
    }
    return models
