"""
Out-Of-Fold (OOF) Probability Estimator.
"""

from typing import Dict, Tuple
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone
from labellens.baseline.models import get_baseline_models


class OutOfFoldEstimator:
    """Computes cross-validated Out-Of-Fold predicted probabilities P(Y|X) across model families."""

    def __init__(self, n_splits: int = 5, random_state: int = 42):
        self.n_splits = n_splits
        self.random_state = random_state

    def compute_oof_probabilities(
        self, X: np.ndarray, y: np.ndarray, model_dict: Dict = None
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Compute out-of-fold probability matrices for all baseline models.

        Args:
            X: Standardized feature array of shape (N, D).
            y: Encoded labels of shape (N,).
            model_dict: Optional mapping of model_name -> estimator.

        Returns:
            oof_primary_probs: Probability matrix P(Y|X) from primary model of shape (N, C).
            all_model_oof: Dictionary mapping model names to their respective OOF probability arrays.
        """
        models = model_dict or get_baseline_models(random_state=self.random_state)
        n_samples = len(y)
        n_classes = len(np.unique(y))

        skf = StratifiedKFold(
            n_splits=self.n_splits, shuffle=True, random_state=self.random_state
        )

        all_model_oof = {
            name: np.zeros((n_samples, n_classes)) for name in models.keys()
        }

        for train_idx, val_idx in skf.split(X, y):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train = y[train_idx]

            for name, model_template in models.items():
                clf = clone(model_template)
                clf.fit(X_train, y_train)
                all_model_oof[name][val_idx] = clf.predict_proba(X_val)

        # Primary model is default xgboost or random_forest
        primary_name = "xgboost" if "xgboost" in all_model_oof else list(all_model_oof.keys())[0]
        oof_primary_probs = all_model_oof[primary_name]

        return oof_primary_probs, all_model_oof
