"""
Data Compatibility Validator for LabelLens.
Enforces strict tabular data readiness, missing/variant label hygiene, class-count
requirements for cross-validation, high-cardinality checks, and dimensionality guards.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


EMPTY_LABEL_TOKENS = {"", "na", "n/a", "nan", "none", "null", "unknown", "?"}


@dataclass
class CompatibilityReport:
    """Structured result of dataset compatibility validation."""

    is_compatible: bool
    n_rows_input: int
    n_rows_valid: int
    dropped_missing_labels: int
    n_features: int
    n_classes: int
    min_class_count: int
    recommended_cv_splits: int
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    high_cardinality_columns: List[str] = field(default_factory=list)
    constant_columns: List[str] = field(default_factory=list)
    valid_row_mask: Optional[np.ndarray] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_compatible": self.is_compatible,
            "n_rows_input": self.n_rows_input,
            "n_rows_valid": self.n_rows_valid,
            "dropped_missing_labels": self.dropped_missing_labels,
            "n_features": self.n_features,
            "n_classes": self.n_classes,
            "min_class_count": self.min_class_count,
            "recommended_cv_splits": self.recommended_cv_splits,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "high_cardinality_columns": list(self.high_cardinality_columns),
            "constant_columns": list(self.constant_columns),
        }


class DataCompatibilityValidator:
    """Validates tabular datasets before running LabelLens detection and ranking."""

    def __init__(
        self,
        target_cv_splits: int = 5,
        min_total_rows: int = 20,
        high_cardinality_threshold: int = 30,
        high_dim_ratio_threshold: float = 0.5,
    ):
        self.target_cv_splits = target_cv_splits
        self.min_total_rows = min_total_rows
        self.high_cardinality_threshold = high_cardinality_threshold
        self.high_dim_ratio_threshold = high_dim_ratio_threshold

    def identify_valid_label_mask(self, y: pd.Series) -> np.ndarray:
        """Return boolean mask of rows with valid non-missing, non-empty labels."""
        mask = ~pd.isna(y).to_numpy(dtype=bool)
        if y.dtype == object or pd.api.types.is_string_dtype(y):
            str_vals = y.fillna("").astype(str).str.strip().str.lower()
            token_ok = ~str_vals.isin(EMPTY_LABEL_TOKENS).to_numpy(dtype=bool)
            mask = mask & token_ok
        return mask

    def validate(
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> CompatibilityReport:
        """Run full compatibility checks on features DataFrame X and label Series y."""
        errors: List[str] = []
        warnings: List[str] = []

        n_input = len(y)
        if len(X) != n_input:
            raise ValueError(f"Feature row count ({len(X)}) does not match label count ({n_input}).")

        valid_mask = self.identify_valid_label_mask(y)
        n_valid = int(np.sum(valid_mask))
        dropped = n_input - n_valid

        if dropped > 0:
            warnings.append(
                f"Dropped {dropped} row(s) with missing, empty, or variant placeholder labels."
            )

        X_valid = X.iloc[valid_mask]
        y_valid = y.iloc[valid_mask]

        if n_valid < self.min_total_rows:
            errors.append(
                f"Insufficient valid rows ({n_valid}); at least {self.min_total_rows} rows required."
            )

        class_counts = y_valid.value_counts() if n_valid > 0 else pd.Series(dtype=int)
        n_classes = int(len(class_counts))
        min_class_count = int(class_counts.min()) if n_classes > 0 else 0

        if n_classes < 2:
            errors.append(f"Classification requires at least 2 valid classes; found {n_classes}.")

        if min_class_count < 2 and n_classes >= 2:
            errors.append(
                f"Smallest class has only {min_class_count} sample(s); at least 2 per class required for stratified CV."
            )

        recommended_splits = min(self.target_cv_splits, max(2, min_class_count))
        if 2 <= min_class_count < self.target_cv_splits:
            warnings.append(
                f"Smallest class has {min_class_count} sample(s) (< {self.target_cv_splits}); "
                f"reducing CV folds from {self.target_cv_splits} to {recommended_splits}."
            )

        # Feature inspection
        n_features = int(X_valid.shape[1]) if n_valid > 0 else int(X.shape[1])
        if n_features < 1:
            errors.append("Dataset contains zero feature columns.")

        constant_cols = []
        high_card_cols = []
        for col in X_valid.columns:
            nunique = int(X_valid[col].nunique(dropna=True))
            if nunique <= 1:
                constant_cols.append(str(col))
            elif X_valid[col].dtype == object or isinstance(X_valid[col].dtype, pd.CategoricalDtype):
                if nunique > self.high_cardinality_threshold:
                    high_card_cols.append(str(col))

        if constant_cols:
            warnings.append(
                f"Detected {len(constant_cols)} constant/zero-variance feature(s): {constant_cols[:5]}."
            )
        if high_card_cols:
            warnings.append(
                f"Detected {len(high_card_cols)} high-cardinality categorical column(s) (> {self.high_cardinality_threshold} unique): "
                f"{high_card_cols[:5]}. Recommended: cap categories or hash-encode to bound memory."
            )

        if n_valid > 0 and n_features / max(1, n_valid) > self.high_dim_ratio_threshold:
            warnings.append(
                f"High feature-to-row ratio ({n_features} features vs {n_valid} rows). "
                "Distance-based signals (k-NN/LOF) may degrade without dimensionality reduction."
            )

        is_compatible = len(errors) == 0
        return CompatibilityReport(
            is_compatible=is_compatible,
            n_rows_input=n_input,
            n_rows_valid=n_valid,
            dropped_missing_labels=dropped,
            n_features=n_features,
            n_classes=n_classes,
            min_class_count=min_class_count,
            recommended_cv_splits=recommended_splits if n_classes >= 2 else 2,
            errors=errors,
            warnings=warnings,
            high_cardinality_columns=high_card_cols,
            constant_columns=constant_cols,
            valid_row_mask=valid_mask,
        )

    @staticmethod
    def check_label_detectability(
        X: np.ndarray,
        y: np.ndarray,
        min_lift_over_majority: float = 0.03,
        random_state: int = 42,
    ) -> Dict[str, Any]:
        """Verify features carry learnable signal above majority-class baseline."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold, cross_val_score
        from sklearn.preprocessing import StandardScaler

        y_arr = np.asarray(y, dtype=np.int64)
        counts = np.bincount(y_arr)
        majority_acc = float(np.max(counts) / max(1, len(y_arr)))

        n_splits = max(2, min(3, int(np.min(counts[counts > 0]))))
        X_scaled = StandardScaler().fit_transform(np.asarray(X, dtype=np.float64))
        clf = LogisticRegression(max_iter=500, random_state=random_state)
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        oof_acc = float(np.mean(cross_val_score(clf, X_scaled, y_arr, cv=skf, scoring="accuracy")))
        lift = oof_acc - majority_acc

        return {
            "oof_accuracy": round(oof_acc, 4),
            "majority_baseline": round(majority_acc, 4),
            "accuracy_lift": round(lift, 4),
            "is_detectable": bool(lift >= min_lift_over_majority),
        }
