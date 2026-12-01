"""
Downstream Model Retraining & Multi-Metric Evaluation (Owner: Paras).
TASK 4.2: Retrains baseline models (Logistic Regression, Random Forest, XGBoost)
on original (D_0) vs corrected (D_fixed) datasets and calculates performance deltas
for Accuracy, F1-Macro, and Balanced Accuracy.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
import xgboost as xgb


class DownstreamRetrainer:
    """
    Evaluates performance deltas before and after applying priority-guided label corrections.

    Supported Models:
        - Logistic Regression
        - Random Forest
        - XGBoost
    
    Evaluated Metrics:
        - Accuracy
        - Macro-averaged F1 Score (F1 Macro)
        - Balanced Accuracy
    """

    def __init__(
        self,
        random_state: int = 42,
        n_folds: int = 5,
        model_names: Optional[List[str]] = None,
        n_jobs: int = 1,
    ):
        """
        Initialize DownstreamRetrainer.

        Args:
            random_state: Seed for reproducibility.
            n_folds: Number of Stratified K-Fold splits for cross-validation.
            model_names: List of models to evaluate. Defaults to ['logistic_regression', 'random_forest', 'xgboost'].
            n_jobs: Number of parallel jobs. Defaults to 1 for robust single-process execution.
        """
        self.random_state = random_state
        self.n_folds = n_folds
        self.n_jobs = n_jobs
        self.model_names = model_names or [
            "logistic_regression",
            "random_forest",
            "xgboost",
        ]

    def _get_model_instance(self, model_name: str) -> Any:
        """Instantiate a standardized classification model."""
        name = model_name.lower().replace(" ", "_").replace("-", "_")
        if name in ("logistic_regression", "lr"):
            return LogisticRegression(
                max_iter=1000,
                random_state=self.random_state,
            )
        elif name in ("random_forest", "rf"):
            return RandomForestClassifier(
                n_estimators=100,
                random_state=self.random_state,
                n_jobs=self.n_jobs,
            )
        elif name in ("xgboost", "xgb"):
            return xgb.XGBClassifier(
                n_estimators=100,
                learning_rate=0.1,
                eval_metric="logloss",
                random_state=self.random_state,
                n_jobs=self.n_jobs,
            )
        else:
            raise ValueError(f"Unknown model name '{model_name}'. Supported: lr, rf, xgb.")

    def evaluate_single_model(
        self,
        model_name: str,
        X: np.ndarray,
        y: np.ndarray,
        X_test: Optional[np.ndarray] = None,
        y_test_clean: Optional[np.ndarray] = None,
        include_auc: bool = True,
    ) -> Dict[str, float]:
        """
        Evaluate a single model on a dataset via holdout test set or Stratified K-Fold CV.

        Returns:
            Dict containing 'accuracy', 'f1_macro', 'balanced_acc'.
        """
        model = self._get_model_instance(model_name)

        if X_test is not None and y_test_clean is not None:
            model.fit(X, y)
            preds = model.predict(X_test)
            auc_val = None
            if hasattr(model, "predict_proba"):
                try:
                    probs = model.predict_proba(X_test)
                    if probs.shape[1] == 2:
                        auc_val = float(roc_auc_score(y_test_clean, probs[:, 1]))
                    else:
                        auc_val = float(roc_auc_score(y_test_clean, probs, multi_class="ovr", average="macro"))
                except Exception:
                    auc_val = None
            res = {
                "accuracy": float(accuracy_score(y_test_clean, preds)),
                "f1_macro": float(f1_score(y_test_clean, preds, average="macro", zero_division=0)),
                "balanced_acc": float(balanced_accuracy_score(y_test_clean, preds)),
            }
            if auc_val is not None:
                res["auc_roc"] = auc_val
            return res

        # Stratified K-Fold cross-validation
        skf = StratifiedKFold(
            n_splits=self.n_folds, shuffle=True, random_state=self.random_state
        )
        scoring = {
            "accuracy": "accuracy",
            "f1_macro": "f1_macro",
            "balanced_acc": "balanced_accuracy",
        }
        cv_results = cross_validate(model, X, y, cv=skf, scoring=scoring, n_jobs=self.n_jobs)
        res = {
            "accuracy": float(np.mean(cv_results["test_accuracy"])),
            "f1_macro": float(np.mean(cv_results["test_f1_macro"])),
            "balanced_acc": float(np.mean(cv_results["test_balanced_acc"])),
        }
        if include_auc and hasattr(model, "predict_proba"):
            try:
                oof_probs = cross_val_predict(model, X, y, cv=skf, method="predict_proba", n_jobs=self.n_jobs)
                if oof_probs.shape[1] == 2:
                    res["auc_roc"] = float(roc_auc_score(y, oof_probs[:, 1]))
                else:
                    res["auc_roc"] = float(roc_auc_score(y, oof_probs, multi_class="ovr", average="macro"))
            except Exception:
                pass
        return res

    def evaluate_dataset(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_test: Optional[np.ndarray] = None,
        y_test_clean: Optional[np.ndarray] = None,
        model_name: str = "xgboost",
    ) -> Dict[str, float]:
        """
        Compute performance metrics for a specific model (default: XGBoost for backward compatibility).
        """
        return self.evaluate_single_model(
            model_name=model_name,
            X=X,
            y=y,
            X_test=X_test,
            y_test_clean=y_test_clean,
        )

    def evaluate_all_models(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_test: Optional[np.ndarray] = None,
        y_test_clean: Optional[np.ndarray] = None,
    ) -> Dict[str, Dict[str, float]]:
        """
        Evaluate all standard baseline models (Logistic Regression, Random Forest, XGBoost).

        Returns:
            Dict mapping model_name -> metrics dict.
        """
        results = {}
        for m_name in self.model_names:
            results[m_name] = self.evaluate_single_model(
                model_name=m_name,
                X=X,
                y=y,
                X_test=X_test,
                y_test_clean=y_test_clean,
            )
        return results

    def compute_metric_deltas(
        self,
        baseline_metrics: Dict[str, float],
        corrected_metrics: Dict[str, float],
    ) -> Dict[str, Dict[str, float]]:
        """Calculate absolute and relative metric improvements (after - before)."""
        report = {}
        for k in baseline_metrics:
            base = float(baseline_metrics[k])
            corr = float(corrected_metrics[k])
            delta = float(corr - base)
            rel_gain = (delta / base * 100) if base != 0 else 0.0
            report[k] = {
                "before": base,
                "after": corr,
                "delta": delta,
                "relative_gain_pct": round(rel_gain, 2),
            }
        return report

    def compare_datasets(
        self,
        X_before: np.ndarray,
        y_before: np.ndarray,
        X_after: np.ndarray,
        y_after: np.ndarray,
        X_test: Optional[np.ndarray] = None,
        y_test_clean: Optional[np.ndarray] = None,
        dataset_name: str = "Benchmark",
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        TASK 4.2 Step 1 to Step 4: Compare baseline (before) vs corrected (after) datasets
        across Logistic Regression, Random Forest, and XGBoost.

        Calculates:
            - Delta Accuracy = Accuracy_after - Accuracy_before
            - Delta F1 = F1_after - F1_before
            - Delta BalancedAccuracy = BA_after - BA_before

        Returns:
            summary_df: Formatted table with columns [dataset, model, before_f1, after_f1, delta_f1, ...]
            detailed_df: Long-format table with all individual metric comparisons.
        """
        before_results = self.evaluate_all_models(
            X=X_before, y=y_before, X_test=X_test, y_test_clean=y_test_clean
        )
        after_results = self.evaluate_all_models(
            X=X_after, y=y_after, X_test=X_test, y_test_clean=y_test_clean
        )

        summary_rows = []
        detailed_rows = []

        model_labels = {
            "logistic_regression": "LR",
            "random_forest": "RF",
            "xgboost": "XGB",
        }

        for model_key in self.model_names:
            b_metrics = before_results[model_key]
            a_metrics = after_results[model_key]
            deltas = self.compute_metric_deltas(b_metrics, a_metrics)

            m_label = model_labels.get(model_key, model_key.upper())

            summary_rows.append(
                {
                    "dataset": dataset_name,
                    "model": m_label,
                    "before_f1": b_metrics["f1_macro"],
                    "after_f1": a_metrics["f1_macro"],
                    "delta_f1": deltas["f1_macro"]["delta"],
                    "before_accuracy": b_metrics["accuracy"],
                    "after_accuracy": a_metrics["accuracy"],
                    "delta_accuracy": deltas["accuracy"]["delta"],
                    "before_balanced_acc": b_metrics["balanced_acc"],
                    "after_balanced_acc": a_metrics["balanced_acc"],
                    "delta_balanced_acc": deltas["balanced_acc"]["delta"],
                }
            )

            for metric_key in ["f1_macro", "accuracy", "balanced_acc"]:
                detailed_rows.append(
                    {
                        "dataset": dataset_name,
                        "model": m_label,
                        "metric": metric_key,
                        "before": b_metrics[metric_key],
                        "after": a_metrics[metric_key],
                        "delta": deltas[metric_key]["delta"],
                        "relative_gain_pct": deltas[metric_key]["relative_gain_pct"],
                    }
                )

        summary_df = pd.DataFrame(summary_rows)
        detailed_df = pd.DataFrame(detailed_rows)

        return summary_df, detailed_df
