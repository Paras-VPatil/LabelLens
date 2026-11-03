r"""
Out-Of-Fold (OOF) Prediction and Probability Estimation Engine.
Generates cross-validated, leakage-aware OOF probability matrices P(Y|X) for classification,
and honest continuous OOF predictions \hat{Y} for regression.
"""

from typing import Dict, Tuple, Optional, Any, Union
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, log_loss, mean_absolute_error, mean_squared_error, r2_score, median_absolute_error

from labellens.modeling.models import get_baseline_models, get_baseline_regressors, resolve_model_name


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


def compute_regression_metrics(y_true: np.ndarray, preds: np.ndarray) -> Dict[str, float]:
    """Calculate continuous regression performance metrics from OOF predictions."""
    y_t = np.asarray(y_true).ravel()
    p = np.asarray(preds).ravel()
    mae = float(mean_absolute_error(y_t, p))
    mse = float(mean_squared_error(y_t, p))
    r2 = float(r2_score(y_t, p))
    medae = float(median_absolute_error(y_t, p))
    return {
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(float(np.sqrt(max(mse, 0.0))), 4),
        "r2": round(r2, 4),
        "median_absolute_error": round(medae, 4),
    }


class OutOfFoldEstimator:
    """Computes cross-validated Out-Of-Fold predictions across model families for classification and regression."""

    def __init__(
        self,
        n_splits: int = 5,
        random_state: int = 42,
        ensemble_method: str = "mean",
        calibrate: bool = False,
        calibration_method: str = "sigmoid",
        task_type: str = "classification",
    ):
        self.n_splits = n_splits
        self.random_state = random_state
        self.ensemble_method = ensemble_method
        self.calibrate = calibrate
        self.calibration_method = calibration_method
        self.task_type = task_type

    def _fit_predict_regression(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        models: Optional[Dict[str, Any]] = None,
        preprocessor: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Compute OOF predictions for continuous regression tasks."""
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        n_samples = len(y_arr)

        raw_models = models or get_baseline_regressors(random_state=self.random_state)
        canonical_models = {}
        for k, v in raw_models.items():
            canonical_key = resolve_model_name(k)
            canonical_models[canonical_key] = v

        for req in ["ridge", "rf", "xgb"]:
            if req not in canonical_models:
                baseline_defaults = get_baseline_regressors(random_state=self.random_state)
                canonical_models[req] = baseline_defaults[req]

        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)

        all_model_oof: Dict[str, np.ndarray] = {
            name: np.full(n_samples, np.nan, dtype=np.float64)
            for name in canonical_models.keys()
        }
        fold_assignments = np.full(n_samples, -1, dtype=np.int64)
        is_dataframe = isinstance(X, pd.DataFrame)
        X_df = X.copy() if is_dataframe else (pd.DataFrame(X) if preprocessor is not None else None)

        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X, y_arr)):
            fold_assignments[val_idx] = fold_idx

            if preprocessor is not None:
                fold_prep = clone(preprocessor) if hasattr(preprocessor, "get_params") else preprocessor.__class__()
                X_train_fold = fold_prep.fit_transform(X_df.iloc[train_idx], y_arr[train_idx])
                if isinstance(X_train_fold, tuple):
                    X_train_fold = X_train_fold[0]
                X_val_fold = fold_prep.transform(X_df.iloc[val_idx])
                if isinstance(X_val_fold, tuple):
                    X_val_fold = X_val_fold[0]
            else:
                X_train_fold = X[train_idx]
                X_val_fold = X[val_idx]

            y_train_fold = y_arr[train_idx]

            for name, model_template in canonical_models.items():
                reg = clone(model_template) if hasattr(model_template, "get_params") else model_template
                reg.fit(X_train_fold, y_train_fold)
                all_model_oof[name][val_idx] = reg.predict(X_val_fold).ravel()

        # Compute ensemble predictions
        stacked = [all_model_oof[k] for k in ["ridge", "rf", "xgb"] if k in all_model_oof]
        oof_preds = np.mean(stacked, axis=0)

        metrics: Dict[str, Dict[str, float]] = {}
        for name, preds in all_model_oof.items():
            metrics[name] = compute_regression_metrics(y_arr, preds)

        metrics["ensemble"] = compute_regression_metrics(y_arr, oof_preds)

        return {
            "oof_preds": oof_preds,
            "oof_probs": oof_preds[:, np.newaxis],  # for backward compatibility
            "all_model_oof": all_model_oof,
            "metrics": metrics,
            "fold_assignments": fold_assignments,
            "task_type": "regression",
            "leakage_free_preprocessing": preprocessor is not None,
        }

    def fit_predict(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        models: Optional[Dict[str, Any]] = None,
        preprocessor: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Compute honest OOF class probabilities or regression predictions.

        Supports classification (default) and regression modes.
        """
        if self.task_type == "regression":
            return self._fit_predict_regression(X=X, y=y, models=models, preprocessor=preprocessor)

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

                if self.calibrate and hasattr(clf, "predict_proba"):
                    try:
                        cal_clf = CalibratedClassifierCV(estimator=clf, method=self.calibration_method, cv=2)
                        cal_clf.fit(X_train_fold, y_train_fold)
                        val_probs = cal_clf.predict_proba(X_val_fold)
                    except Exception:
                        clf.fit(X_train_fold, y_train_fold)
                        val_probs = clf.predict_proba(X_val_fold)
                else:
                    clf.fit(X_train_fold, y_train_fold)
                    val_probs = clf.predict_proba(X_val_fold)

                # Ensure probability row dimension matches n_classes
                if val_probs.shape[1] < n_classes:
                    full_probs = np.zeros((len(val_idx), n_classes))
                    full_probs[:, getattr(clf, "classes_", np.arange(val_probs.shape[1]))] = val_probs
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
            "task_type": "classification",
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
