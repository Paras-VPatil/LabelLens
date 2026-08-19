"""
Data Profiler for auditing class balance, target detection, and missing values.
"""

from typing import Dict, Any
import pandas as pd
import numpy as np


class DataProfiler:
    """Profiles tabular data properties, class distributions, and data quality issues."""

    def profile(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """Perform comprehensive data profiling.

        Args:
            X: Feature matrix.
            y: Target labels.

        Returns:
            Dict containing metadata and summary statistics.
        """
        n_samples, n_features = X.shape
        unique_classes, counts = np.unique(y.dropna(), return_counts=True)
        class_balance = dict(zip([str(c) for c in unique_classes], [int(cnt) for cnt in counts]))

        task_type = "binary" if len(unique_classes) == 2 else "multiclass"

        missing_counts = X.isnull().sum().to_dict()
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

        return {
            "n_samples": n_samples,
            "n_features": n_features,
            "task_type": task_type,
            "num_classes": len(unique_classes),
            "class_distribution": class_balance,
            "numeric_columns": numeric_cols,
            "categorical_columns": categorical_cols,
            "missing_values_per_column": missing_counts,
            "total_missing_cells": int(X.isnull().sum().sum()),
        }
