"""
Data Preprocessor handling imputation, feature scaling, and categorical encoding.
"""

from typing import Tuple, Optional, Dict, Any, Union
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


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

        self.column_transformer: Optional[ColumnTransformer] = None
        self.label_encoder = LabelEncoder()
        self.numeric_cols = []
        self.categorical_cols = []
        self.feature_names = []
        self.label_mapping: Dict[Any, int] = {}
        self.is_fitted = False

    def _build_scaler(self):
        if self.scaling == "standard":
            return StandardScaler()
        elif self.scaling == "minmax":
            return MinMaxScaler()
        elif self.scaling == "robust":
            return RobustScaler()
        elif self.scaling in ["none", None]:
            return "passthrough"
        else:
            raise ValueError(f"Unsupported scaling method: '{self.scaling}'. Expected standard, minmax, robust, or none.")

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "DataPreprocessor":
        """Fit preprocessor pipelines on features X and target y."""
        X_df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.numeric_cols = X_df.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols = X_df.select_dtypes(exclude=[np.number]).columns.tolist()

        transformers = []
        if self.numeric_cols:
            num_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy=self.impute_numeric)),
                ("scaler", self._build_scaler())
            ])
            transformers.append(("numeric", num_pipe, self.numeric_cols))

        if self.categorical_cols:
            cat_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy=self.impute_categorical, fill_value="missing")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
            ])
            transformers.append(("categorical", cat_pipe, self.categorical_cols))

        if not transformers:
            raise ValueError("No valid numeric or categorical columns found in feature matrix X.")

        self.column_transformer = ColumnTransformer(transformers=transformers, remainder="drop")
        self.column_transformer.fit(X_df)

        # Build feature names
        feature_names = []
        if self.numeric_cols:
            feature_names.extend([str(c) for c in self.numeric_cols])
        if self.categorical_cols:
            cat_encoder = self.column_transformer.named_transformers_["categorical"].named_steps["encoder"]
            cat_feature_names = cat_encoder.get_feature_names_out(self.categorical_cols)
            feature_names.extend([str(c) for c in cat_feature_names])

        self.feature_names = feature_names

        # Target encoding fit
        y_vals = y.values if isinstance(y, (pd.Series, pd.DataFrame)) else np.asarray(y)
        if isinstance(y, pd.DataFrame):
            y_vals = y_vals.ravel()
        self.label_encoder.fit(y_vals)
        self.label_mapping = {
            str(cls_): int(idx_) for idx_, cls_ in enumerate(self.label_encoder.classes_)
        }
        self.is_fitted = True
        return self

    def transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Transform X (and optionally y) using fitted preprocessor."""
        if not self.is_fitted:
            raise RuntimeError("DataPreprocessor must be fitted before calling transform().")

        X_df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        X_clean = self.column_transformer.transform(X_df)

        if y is not None:
            y_vals = y.values if isinstance(y, (pd.Series, pd.DataFrame)) else np.asarray(y)
            if isinstance(y, pd.DataFrame):
                y_vals = y_vals.ravel()
            y_clean = self.label_encoder.transform(y_vals)
            return X_clean.astype(np.float64), y_clean.astype(np.int64)

        return X_clean.astype(np.float64)

    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
        """Fit preprocessors and transform raw X, y into standardized numpy arrays."""
        self.fit(X, y)
        return self.transform(X, y)

