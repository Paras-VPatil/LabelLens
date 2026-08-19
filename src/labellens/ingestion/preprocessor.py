"""
Data Preprocessor handling imputation, feature scaling, and categorical encoding.
"""

from typing import Tuple, Optional
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler, LabelEncoder
from sklearn.impute import SimpleImputer


class DataPreprocessor:
    """Preprocesses and standardizes raw feature matrices into clean numerical arrays."""

    def __init__(
        self,
        scaling: str = "standard",
        impute_numeric: str = "median",
        impute_categorical: str = "most_frequent",
    ):
        self.scaling = scaling
        self.impute_numeric = impute_numeric
        self.impute_categorical = impute_categorical

        self.numeric_imputer: Optional[SimpleImputer] = None
        self.categorical_imputer: Optional[SimpleImputer] = None
        self.scaler = None
        self.label_encoder = LabelEncoder()
        self.feature_names = []

    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
        """Fit preprocessors and transform raw X, y into standardized numpy arrays."""
        X_df = X.copy()
        numeric_cols = X_df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = X_df.select_dtypes(exclude=[np.number]).columns.tolist()

        # Handle numeric features
        if numeric_cols:
            self.numeric_imputer = SimpleImputer(strategy=self.impute_numeric)
            X_df[numeric_cols] = self.numeric_imputer.fit_transform(X_df[numeric_cols])

        # Handle categorical features (One-Hot Encoding)
        if categorical_cols:
            self.categorical_imputer = SimpleImputer(strategy=self.impute_categorical)
            X_df[categorical_cols] = self.categorical_imputer.fit_transform(X_df[categorical_cols])
            X_encoded = pd.get_dummies(X_df, columns=categorical_cols, drop_first=True)
        else:
            X_encoded = X_df

        self.feature_names = X_encoded.columns.tolist()
        X_vals = X_encoded.values

        # Scaling
        if self.scaling == "standard":
            self.scaler = StandardScaler()
            X_clean = self.scaler.fit_transform(X_vals)
        elif self.scaling == "minmax":
            self.scaler = MinMaxScaler()
            X_clean = self.scaler.fit_transform(X_vals)
        elif self.scaling == "robust":
            self.scaler = RobustScaler()
            X_clean = self.scaler.fit_transform(X_vals)
        else:
            X_clean = X_vals

        # Target encoding
        y_clean = self.label_encoder.fit_transform(y.values)

        return X_clean, y_clean
