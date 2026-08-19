"""
Data Loader supporting CSV, Parquet, and in-memory tabular representations.
"""

from pathlib import Path
from typing import Union, Tuple, Optional
import pandas as pd


class DataLoader:
    """Robust tabular data ingestion engine."""

    def __init__(self, target_column: Optional[str] = None):
        self.target_column = target_column

    def load(self, file_path: Union[str, Path]) -> pd.DataFrame:
        """Load tabular data from CSV or Parquet format."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found at: {path}")

        if path.suffix.lower() == ".csv":
            return pd.read_csv(path)
        elif path.suffix.lower() in [".parquet", ".pq"]:
            return pd.read_parquet(path)
        else:
            raise ValueError(f"Unsupported file format: {path.suffix}. Expected .csv or .parquet")

    def split_features_target(
        self, df: pd.DataFrame, target_column: Optional[str] = None
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Split dataframe into feature matrix X and target vector y."""
        target_col = target_column or self.target_column
        if target_col is None or target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in dataframe.")

        X = df.drop(columns=[target_col])
        y = df[target_col]
        return X, y
