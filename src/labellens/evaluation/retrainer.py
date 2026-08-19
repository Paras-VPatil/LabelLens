"""
Downstream Model Retraining & Multi-Metric Evaluation (Owner: Paras).
Automated pipeline to retrain models on corrected data and evaluate before/after metric deltas.
"""

from typing import Dict, Any
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
from sklearn.model_selection import cross_validate, StratifiedKFold
import xgboost as xgb


class DownstreamRetrainer:
    """Evaluates performance deltas before and after applying priority-guided corrections."""

    def __init__(self, random_state: int = 42, n_folds: int = 5):
        self.random_state = random_state
        self.n_folds = n_folds

    def evaluate_dataset(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_test: np.ndarray = None,
        y_test_clean: np.ndarray = None,
    ) -> Dict[str, float]:
        """Compute performance metrics (Accuracy, F1-Macro, Balanced Acc)."""
        model = xgb.XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            eval_metric="logloss",
            random_state=self.random_state,
        )

        if X_test is not None and y_test_clean is not None:
            model.fit(X, y)
            preds = model.predict(X_test)
            return {
                "accuracy": float(accuracy_score(y_test_clean, preds)),
                "f1_macro": float(f1_score(y_test_clean, preds, average="macro")),
                "balanced_acc": float(
                    balanced_accuracy_score(y_test_clean, preds)
                ),
            }

        # Cross-validated on training partition
        skf = StratifiedKFold(
            n_splits=self.n_folds, shuffle=True, random_state=self.random_state
        )
        scoring = ["accuracy", "f1_macro", "balanced_accuracy"]
        cv_results = cross_validate(model, X, y, cv=skf, scoring=scoring)

        return {
            "accuracy": float(np.mean(cv_results["test_accuracy"])),
            "f1_macro": float(np.mean(cv_results["test_f1_macro"])),
            "balanced_acc": float(np.mean(cv_results["test_balanced_accuracy"])),
        }

    def compute_metric_deltas(
        self, baseline_metrics: Dict[str, float], corrected_metrics: Dict[str, float]
    ) -> Dict[str, Dict[str, float]]:
        """Calculate relative and absolute metric gains."""
        report = {}
        for k in baseline_metrics:
            base = baseline_metrics[k]
            corr = corrected_metrics[k]
            delta = corr - base
            rel_gain = (delta / base * 100) if base != 0 else 0.0
            report[k] = {
                "before": round(base, 4),
                "after": round(corr, 4),
                "delta": round(delta, 4),
                "relative_gain_pct": round(rel_gain, 2),
            }
        return report
