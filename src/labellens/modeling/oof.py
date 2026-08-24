"""
Out-Of-Fold (OOF) Probability Estimation Engine (Owner: Paras - TASK-002).
Generates cross-validated, leakage-aware OOF probability matrices P(Y|X) for baseline model families.
"""

from typing import Dict, Tuple, Optional, Any, Union
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, log_loss

from labellens.modeling.models import get_baseline_models, resolve_model_name


def validate_oof_probabilities(probs: np.ndarray, n_samples: int, n_classes: int) -> None:
    """Validate shape, finiteness, range, and probability row sums.
    
    Raises:
        AssertionError / ValueError if probability matrix fails mathematical validity.
    """
    if not isinstance(probs, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray, got {type(probs)}")
    
    if probs.shape != (n_samples, n_classes):
        raise ValueError(f"Shape mismatch: expected ({n_samples}, {n_classes}), got {probs.shape}")

    if np.isnan(probs).any():
        raise ValueError("OOF probability matrix contains NaN values (incomplete coverage).")

    if np.isinf(probs).any():
        raise ValueError("OOF probability matrix contains Infinite values.")

    if not np.all(probs >= -1e-9) or not np.all(probs <= 1.0 + 1e-9):
        raise ValueError(f"Probabilities out of valid range [0, 1]: min={probs.min()}, max={probs.max()}")

    row_sums = probs.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-5):
        max_deviation = np.max(np.abs(row_sums - 1.0))
        raise ValueError(f"Probability rows do not sum to 1.0 (max deviation={max_deviation})")


def compute_model_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    """Calculate standard and internal classification performance metrics from OOF probabilities."""
    preds = np.argmax(probs, axis=1)
    
    acc = float(accuracy_score(y_true, preds))
    f1_macro = float(f1_score(y_true, preds, average="macro"))
    balanced_acc = float(balanced_accuracy_score(y_true, preds))
    
    # Internal metric for probability calibration quality
    probs_clipped = np.clip(probs, 1e-15, 1.0 - 1e-15)
    probs_clipped = probs_clipped / probs_clipped.sum(axis=1, keepdims=True)
    loss = float(log_loss(y_true, probs_clipped))
    
    return {
        "accuracy": round(acc, 4),
        "f1_macro": round(f1_macro, 4),
        "balanced_accuracy": round(balanced_acc, 4),
        "log_loss": round(loss, 4),
    }


class OutOfFoldEstimator:
    """Computes cross-validated Out-Of-Fold predicted probabilities P(Y|X) across model families."""

    def __init__(
        self,
        n_splits: int = 5,
        random_state: int = 42,
        ensemble_method: str = "mean",
    ):
        self.n_splits = n_splits
        self.random_state = random_state
        self.ensemble_method = ensemble_method

    def fit_predict(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        models: Optional[Dict[str, Any]] = None,
        preprocessor: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Compute honest OOF class probabilities for all baseline models and the ensemble.

        Supports two execution modes:
        - Mode 1: Preprocessed array X (global preprocessing applied upstream).
        - Mode 2: Raw DataFrame X + preprocessor instance (leakage-free fold-level fitting).

        Args:
            X: Feature matrix of shape (N, D) (NumPy array or pandas DataFrame).
            y: Encoded labels of shape (N,) (NumPy array or pandas Series).
            models: Optional dict of model instances. Defaults to {'lr', 'rf', 'xgb'}.
            preprocessor: Optional DataPreprocessor instance for fold-level transformation.

        Returns:
            Dictionary containing:
                - 'oof_probs': (N, C) ensemble probability matrix.
                - 'all_model_oof': dict strictly mapping {'lr', 'rf', 'xgb'} -> (N, C) arrays.
                - 'metrics': dictionary of performance metrics for all models and ensemble.
                - 'fold_assignments': (N,) array recording fold index for each sample.
                - 'oof_pred_labels': dict of hard predicted labels for each model and ensemble.
                - 'leakage_free_preprocessing': bool flag indicating whether fold preprocessing was used.
        """
        y_arr = np.asarray(y).ravel()
        n_samples = len(y_arr)
        unique_classes = np.unique(y_arr)
        n_classes = len(unique_classes)

        # Build / normalize models dictionary to canonical keys strictly: lr, rf, xgb
        raw_models = models or get_baseline_models(random_state=self.random_state)
        canonical_models = {}
        for k, v in raw_models.items():
            canonical_key = resolve_model_name(k)
            canonical_models[canonical_key] = v

        # Ensure all required baseline models are present
        for required_key in ["lr", "rf", "xgb"]:
            if required_key not in canonical_models:
                baseline_defaults = get_baseline_models(random_state=self.random_state)
                canonical_models[required_key] = baseline_defaults[required_key]

        skf = StratifiedKFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.random_state
        )

        # Initialize OOF storage with NaN to verify complete coverage
        all_model_oof: Dict[str, np.ndarray] = {
            name: np.full((n_samples, n_classes), np.nan, dtype=np.float64)
            for name in canonical_models.keys()
        }
        fold_assignments = np.full(n_samples, -1, dtype=np.int64)

        is_dataframe = isinstance(X, pd.DataFrame)
        X_df = X.copy() if is_dataframe else (pd.DataFrame(X) if preprocessor is not None else None)

        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y_arr)):
            fold_assignments[val_idx] = fold_idx

            # Mode 2: Leakage-free fold-level preprocessing
            if preprocessor is not None:
                fold_prep = clone(preprocessor) if hasattr(preprocessor, "get_params") else preprocessor.__class__()
                X_train_fold = fold_prep.fit_transform(X_df.iloc[train_idx], y_arr[train_idx])
                if isinstance(X_train_fold, tuple):
                    X_train_fold = X_train_fold[0]
                X_val_fold = fold_prep.transform(X_df.iloc[val_idx])
                if isinstance(X_val_fold, tuple):
                    X_val_fold = X_val_fold[0]
                y_train_fold = y_arr[train_idx]
            else:
                # Mode 1: Preprocessed arrays
                X_train_fold = X[train_idx]
                X_val_fold = X[val_idx]
                y_train_fold = y_arr[train_idx]

            # Fit each model on training fold and predict probabilities on validation fold
            for name, model_template in canonical_models.items():
                clf = clone(model_template) if hasattr(model_template, "get_params") else model_template
                clf.fit(X_train_fold, y_train_fold)
                val_probs = clf.predict_proba(X_val_fold)

                # Ensure probability row dimension matches n_classes
                if val_probs.shape[1] < n_classes:
                    full_probs = np.zeros((len(val_idx), n_classes))
                    full_probs[:, clf.classes_] = val_probs
                    val_probs = full_probs

                all_model_oof[name][val_idx] = val_probs

        # Verify no NaN remains across all models
        for name, probs in all_model_oof.items():
            validate_oof_probabilities(probs, n_samples, n_classes)

        # Create ensemble OOF probability matrix: mean across LR, RF, XGB
        stacked_models = [all_model_oof["lr"], all_model_oof["rf"], all_model_oof["xgb"]]
        oof_probs = np.mean(stacked_models, axis=0)

        # Re-normalize row sums to 1.0 to eliminate slight floating-point averaging drifts
        oof_probs = oof_probs / oof_probs.sum(axis=1, keepdims=True)
        validate_oof_probabilities(oof_probs, n_samples, n_classes)

        # Compute evaluation metrics
        metrics: Dict[str, Dict[str, float]] = {}
        oof_pred_labels: Dict[str, np.ndarray] = {}

        for name, probs in all_model_oof.items():
            metrics[name] = compute_model_metrics(y_arr, probs)
            oof_pred_labels[name] = np.argmax(probs, axis=1)

        metrics["ensemble"] = compute_model_metrics(y_arr, oof_probs)
        oof_pred_labels["ensemble"] = np.argmax(oof_probs, axis=1)

        return {
            "oof_probs": oof_probs,
            "all_model_oof": all_model_oof,
            "metrics": metrics,
            "fold_assignments": fold_assignments,
            "oof_pred_labels": oof_pred_labels,
            "leakage_free_preprocessing": preprocessor is not None,
        }

    def compute_oof_probabilities(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        model_dict: Optional[Dict] = None,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Backwards compatibility wrapper returning (oof_probs, all_model_oof)."""
        result = self.fit_predict(X=X, y=y, models=model_dict)
        return result["oof_probs"], result["all_model_oof"]
