from typing import Union, Optional, Tuple, Dict, Any
from pathlib import Path
import numpy as np
import pandas as pd

from labellens.ingestion.loader import DataLoader
from labellens.ingestion.profiler import DataProfiler
from labellens.ingestion.preprocessor import DataPreprocessor


def ingest_dataset(
    df_or_path: Union[pd.DataFrame, str, Path],
    target_column: Optional[str] = None,
    dataset_name: str = "tabular_dataset",
    scaling: str = "standard",
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """High-level ingestion pipeline entrypoint conforming to frozen contract.

    Args:
        df_or_path: Pre-loaded DataFrame or path to CSV/Parquet file.
        target_column: Name of target column (optional).
        dataset_name: Identifier for metadata.
        scaling: Scaling strategy ('standard', 'minmax', 'robust', 'none').

    Returns:
        Tuple of (X: np.ndarray, y: np.ndarray, metadata: Dict[str, Any]).
    """
    loader = DataLoader(target_column=target_column)

    if isinstance(df_or_path, (str, Path)):
        df = loader.load(df_or_path)
    elif isinstance(df_or_path, pd.DataFrame):
        df = df_or_path
    else:
        raise ValueError("df_or_path must be a pandas DataFrame or file path string/Path.")

    X_raw, y_raw = loader.split_features_target(df, target_column)
    profiler = DataProfiler()
    meta = profiler.profile(X_raw, y_raw, dataset_name=dataset_name)

    preprocessor = DataPreprocessor(scaling=scaling)
    X_clean, y_clean = preprocessor.fit_transform(X_raw, y_raw)

    meta["feature_names"] = preprocessor.feature_names
    meta["processed_n_features"] = int(X_clean.shape[1])
    meta["label_mapping"] = preprocessor.label_mapping
    meta["scaling"] = scaling

    return X_clean, y_clean, meta


__all__ = ["DataLoader", "DataProfiler", "DataPreprocessor", "ingest_dataset"]

