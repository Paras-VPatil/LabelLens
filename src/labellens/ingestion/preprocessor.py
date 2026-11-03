"""
Data Preprocessor handling imputation, feature scaling, categorical encoding,
high-cardinality protection, date feature extraction, and text column handling.
"""

from typing import Tuple, Optional, Dict, Any, Union, List, Set
import re
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler, LabelEncoder, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


class DataPreprocessor(BaseEstimator, TransformerMixin):
    """Preprocesses and standardizes raw feature matrices into clean numerical arrays."""

    # Common patterns for ID column names
    _ID_NAME_PATTERNS = re.compile(
        r"^(id|.*_id|id_.*|uuid|guid|index|row_id|sample_id|record_id|patient_id|user_id|customer_id)$",
        re.IGNORECASE
    )

    def __init__(
        self,
        scaling: str = "standard",
        impute_numeric: str = "median",
        impute_categorical: str = "most_frequent",
        drop_constant_cols: bool = True,
        drop_id_cols: bool = True,
        extract_date_features: bool = True,
        max_categorical_cardinality: Optional[int] = None,
        handle_text_columns: bool = True,
        max_text_features: int = 50,
        task_type: str = "classification",
    ):
        self.scaling = scaling
        self.impute_numeric = impute_numeric
        self.impute_categorical = impute_categorical
        self.drop_constant_cols = drop_constant_cols
        self.drop_id_cols = drop_id_cols
        self.extract_date_features = extract_date_features
        self.max_categorical_cardinality = max_categorical_cardinality
        self.handle_text_columns = handle_text_columns
        self.max_text_features = max_text_features
        self.task_type = task_type

        self.column_transformer: Optional[ColumnTransformer] = None
        self.label_encoder = LabelEncoder()
        self.numeric_cols: List[str] = []
        self.categorical_cols: List[str] = []
        self.text_cols: List[str] = []
        self.date_cols: List[str] = []
        self.dropped_constant_cols: List[str] = []
        self.dropped_id_cols: List[str] = []
        self.top_categories_map: Dict[str, Set[str]] = {}
        self.text_vectorizers: Dict[str, TfidfVectorizer] = {}
        self.feature_names: List[str] = []
        self.label_mapping: Dict[Any, int] = {}
        self.is_fitted: bool = False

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

    def _detect_id_columns(self, df: pd.DataFrame) -> List[str]:
        """Detect columns that are pure or near-pure unique record identifiers."""
        id_cols = []
        n_rows = len(df)
        if n_rows < 10:
            return id_cols

        for col in df.columns:
            col_str = str(col).strip()
            # If name matches typical ID regex and high uniqueness
            has_id_name = bool(self._ID_NAME_PATTERNS.match(col_str))
            n_unique = df[col].nunique(dropna=False)
            uniqueness_ratio = n_unique / max(n_rows, 1)

            is_str_or_obj = pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object

            if has_id_name and uniqueness_ratio >= 0.8:
                id_cols.append(col)
            elif uniqueness_ratio >= 0.99 and not pd.api.types.is_float_dtype(df[col]):
                # If 99%+ unique and not continuous float (e.g. string UUIDs, integer keys)
                if has_id_name or is_str_or_obj or pd.api.types.is_integer_dtype(df[col]):
                    if has_id_name or (n_rows >= 30 and uniqueness_ratio == 1.0):
                        id_cols.append(col)

        return id_cols

    def _detect_date_columns(self, df: pd.DataFrame) -> List[str]:
        """Detect datetime or ISO parseable date string columns."""
        date_cols = []
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                date_cols.append(col)
                continue
            # Check string columns for date patterns if small sample parses cleanly
            is_str_or_obj = pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object
            if is_str_or_obj and len(df) > 0:
                sample = df[col].dropna().head(20).astype(str)
                if len(sample) >= 3:
                    date_pattern = re.compile(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[ T]\d{1,2}:\d{2}(?::\d{2})?)?")
                    matches = sum(bool(date_pattern.match(val.strip())) for val in sample)
                    if matches / len(sample) >= 0.8:
                        date_cols.append(col)
        return date_cols

    def _detect_text_columns(self, df: pd.DataFrame) -> List[str]:
        """Detect free-text columns (long strings with spaces) suited for TF-IDF."""
        text_cols = []
        for col in df.columns:
            is_str_or_obj = pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object
            if is_str_or_obj and len(df) > 0:
                sample = df[col].dropna().head(50).astype(str)
                if len(sample) > 0:
                    avg_len = sample.str.len().mean()
                    avg_spaces = sample.str.count(" ").mean()
                    # If average string length > 30 chars and has multiple spaces, treat as text
                    if avg_len >= 30 and avg_spaces >= 3:
                        text_cols.append(col)
        return text_cols

    def _expand_date_features(self, df: pd.DataFrame, date_cols: List[str]) -> pd.DataFrame:
        """Extract year, month, day, dayofweek, and hour from date columns."""
        df_out = df.copy()
        for col in date_cols:
            try:
                dt_series = pd.to_datetime(df_out[col], errors="coerce")
                col_name = str(col)
                df_out[f"{col_name}__year"] = dt_series.dt.year.fillna(2000).astype(float)
                df_out[f"{col_name}__month"] = dt_series.dt.month.fillna(1).astype(float)
                df_out[f"{col_name}__day"] = dt_series.dt.day.fillna(1).astype(float)
                df_out[f"{col_name}__dayofweek"] = dt_series.dt.dayofweek.fillna(0).astype(float)
                if dt_series.dt.hour.nunique() > 1:
                    df_out[f"{col_name}__hour"] = dt_series.dt.hour.fillna(0).astype(float)
                df_out = df_out.drop(columns=[col])
            except Exception:
                pass
        return df_out

    def fit(self, X: pd.DataFrame, y: Union[pd.Series, np.ndarray]) -> "DataPreprocessor":
        """Fit preprocessor pipelines on features X and target y."""
        X_df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)

        # 1. Drop constant columns
        if self.drop_constant_cols:
            constant_cols = [
                c for c in X_df.columns if X_df[c].nunique(dropna=False) <= 1
            ]
            self.dropped_constant_cols = constant_cols
            if constant_cols:
                X_df = X_df.drop(columns=constant_cols)

        # 2. Detect & drop ID columns
        if self.drop_id_cols:
            id_cols = self._detect_id_columns(X_df)
            self.dropped_id_cols = id_cols
            if id_cols:
                X_df = X_df.drop(columns=id_cols)

        # 3. Extract date features
        if self.extract_date_features:
            self.date_cols = self._detect_date_columns(X_df)
            if self.date_cols:
                X_df = self._expand_date_features(X_df, self.date_cols)

        # 4. Detect text columns for TF-IDF vs standard categorical
        if self.handle_text_columns:
            self.text_cols = self._detect_text_columns(X_df)
        else:
            self.text_cols = []

        # Fit text vectorizers if any
        self.text_vectorizers = {}
        for tcol in self.text_cols:
            vec = TfidfVectorizer(
                max_features=self.max_text_features,
                stop_words="english",
                token_pattern=r"(?u)\b\w+\b"
            )
            raw_text = X_df[tcol].fillna("").astype(str).tolist()
            vec.fit(raw_text)
            self.text_vectorizers[tcol] = vec
            X_df = X_df.drop(columns=[tcol])

        # Separate remaining numeric and categorical columns
        self.numeric_cols = X_df.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols = X_df.select_dtypes(exclude=[np.number]).columns.tolist()

        # 5. High-cardinality capping on categorical columns
        self.top_categories_map = {}
        if self.categorical_cols and self.max_categorical_cardinality and self.max_categorical_cardinality > 0:
            for cat_col in self.categorical_cols:
                if X_df[cat_col].nunique() > self.max_categorical_cardinality:
                    top_vals = set(
                        X_df[cat_col].value_counts().head(self.max_categorical_cardinality - 1).index.astype(str)
                    )
                    self.top_categories_map[cat_col] = top_vals
                    # Cap in place for fitting
                    X_df[cat_col] = X_df[cat_col].astype(str).apply(
                        lambda v: v if v in top_vals else "__other__"
                    )

        # Build column transformer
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

        if not transformers and not self.text_vectorizers:
            raise ValueError("No valid numeric, categorical, or text columns found in feature matrix X.")

        if transformers:
            self.column_transformer = ColumnTransformer(transformers=transformers, remainder="drop")
            self.column_transformer.fit(X_df)

        # Build feature names
        feature_names = []
        if self.numeric_cols:
            feature_names.extend([str(c) for c in self.numeric_cols])
        if self.categorical_cols and self.column_transformer is not None:
            cat_encoder = self.column_transformer.named_transformers_["categorical"].named_steps["encoder"]
            cat_feature_names = cat_encoder.get_feature_names_out(self.categorical_cols)
            feature_names.extend([str(c) for c in cat_feature_names])
        for tcol, vec in self.text_vectorizers.items():
            words = vec.get_feature_names_out()
            feature_names.extend([f"{tcol}__tfidf_{w}" for w in words])

        self.feature_names = feature_names

        # Target processing: regression vs classification
        y_vals = y.values if isinstance(y, (pd.Series, pd.DataFrame)) else np.asarray(y)
        if isinstance(y_vals, np.ndarray) and y_vals.ndim > 1:
            y_vals = y_vals.ravel()

        if self.task_type == "regression":
            self.label_mapping = {}
        else:
            self.label_encoder.fit(y_vals)
            self.label_mapping = {
                str(cls_): int(idx_) for idx_, cls_ in enumerate(self.label_encoder.classes_)
            }

        self.is_fitted = True
        return self

    def transform(
        self,
        X: pd.DataFrame,
        y: Optional[Union[pd.Series, np.ndarray]] = None
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Transform X (and optionally y) using fitted preprocessor."""
        if not self.is_fitted:
            raise RuntimeError("DataPreprocessor must be fitted before calling transform().")

        X_df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)

        # Drop constant columns identified in fit
        if self.dropped_constant_cols:
            cols_to_drop = [c for c in self.dropped_constant_cols if c in X_df.columns]
            if cols_to_drop:
                X_df = X_df.drop(columns=cols_to_drop)

        # Drop ID columns identified in fit
        if self.dropped_id_cols:
            cols_to_drop = [c for c in self.dropped_id_cols if c in X_df.columns]
            if cols_to_drop:
                X_df = X_df.drop(columns=cols_to_drop)

        # Extract date features
        if self.date_cols:
            cols_to_expand = [c for c in self.date_cols if c in X_df.columns]
            if cols_to_expand:
                X_df = self._expand_date_features(X_df, cols_to_expand)

        # Extract text vectorizer arrays
        text_arrays = []
        for tcol, vec in self.text_vectorizers.items():
            if tcol in X_df.columns:
                raw_text = X_df[tcol].fillna("").astype(str).tolist()
                text_feats = vec.transform(raw_text).toarray()
                text_arrays.append(text_feats)
                X_df = X_df.drop(columns=[tcol])
            else:
                text_arrays.append(np.zeros((len(X_df), len(vec.get_feature_names_out()))))

        # Apply high-cardinality mapping
        for cat_col, top_vals in self.top_categories_map.items():
            if cat_col in X_df.columns:
                X_df[cat_col] = X_df[cat_col].astype(str).apply(
                    lambda v: v if v in top_vals else "__other__"
                )

        # Transform numeric and categorical features
        if self.column_transformer is not None:
            # Check for any missing columns expected by column transformer and fill them
            for col in self.numeric_cols:
                if col not in X_df.columns:
                    X_df[col] = np.nan
            for col in self.categorical_cols:
                if col not in X_df.columns:
                    X_df[col] = "missing"

            X_main = self.column_transformer.transform(X_df)
        else:
            X_main = np.empty((len(X_df), 0), dtype=np.float64)

        if text_arrays:
            X_clean = np.hstack([X_main] + text_arrays) if X_main.shape[1] > 0 else np.hstack(text_arrays)
        else:
            X_clean = X_main

        if y is not None:
            y_vals = y.values if isinstance(y, (pd.Series, pd.DataFrame)) else np.asarray(y)
            if isinstance(y_vals, np.ndarray) and y_vals.ndim > 1:
                y_vals = y_vals.ravel()

            if self.task_type == "regression":
                y_clean = y_vals.astype(np.float64)
            else:
                y_clean = self.label_encoder.transform(y_vals).astype(np.int64)
            return X_clean.astype(np.float64), y_clean

        return X_clean.astype(np.float64)

    def fit_transform(
        self,
        X: pd.DataFrame,
        y: Union[pd.Series, np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Fit preprocessors and transform raw X, y into standardized numpy arrays."""
        self.fit(X, y)
        return self.transform(X, y)
