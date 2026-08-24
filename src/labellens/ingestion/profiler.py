"""
Data Profiler for auditing class balance, target detection, and missing values.
"""

from typing import Dict, Any
import pandas as pd
import numpy as np


class DataProfiler:
    """Profiles tabular data properties, class distributions, and data quality issues."""

    def profile(self, X: Any, y: Any, dataset_name: str = "tabular_dataset") -> Dict[str, Any]:
        """Perform comprehensive data profiling.

        Args:
            X: Feature matrix (pd.DataFrame or np.ndarray).
            y: Target labels (pd.Series or np.ndarray).
            dataset_name: Optional identifier for dataset.

        Returns:
            Dict containing metadata and summary statistics.
        """
        if isinstance(X, np.ndarray):
            X_df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
        elif isinstance(X, pd.DataFrame):
            X_df = X
        else:
            X_df = pd.DataFrame(X)

        if isinstance(y, (pd.Series, pd.DataFrame)):
            y_series = y.iloc[:, 0] if isinstance(y, pd.DataFrame) else y
        else:
            y_series = pd.Series(y)

        n_samples, n_features = X_df.shape
        non_null_y = y_series.dropna()
        unique_classes, counts = np.unique(non_null_y, return_counts=True)
        class_balance = {str(c): int(cnt) for c, cnt in zip(unique_classes, counts)}

        task_type = "binary" if len(unique_classes) == 2 else "multiclass"

        missing_counts = {str(col): int(val) for col, val in X_df.isnull().sum().to_dict().items()}
        numeric_cols = [str(c) for c in X_df.select_dtypes(include=[np.number]).columns.tolist()]
        categorical_cols = [str(c) for c in X_df.select_dtypes(exclude=[np.number]).columns.tolist()]
        n_duplicates = int(X_df.duplicated().sum())

        return {
            "dataset_name": dataset_name,
            "n_samples": int(n_samples),
            "n_features": int(n_features),
            "task_type": task_type,
            "num_classes": int(len(unique_classes)),
            "class_distribution": class_balance,
            "numeric_columns": numeric_cols,
            "categorical_columns": categorical_cols,
            "missing_values_per_column": missing_counts,
            "total_missing_cells": int(X_df.isnull().sum().sum()),
            "n_duplicates": n_duplicates,
        }

