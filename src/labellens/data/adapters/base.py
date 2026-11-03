"""
Base DataAdapter interface for multi-format tabular and multimodal data ingestion.
Enables pluggable data source support (CSV, TSV, JSON, Parquet, etc.) without modifying core ML pipeline.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Union, Optional, List, Dict, Any
import pandas as pd


class BaseDataAdapter(ABC):
    """Abstract interface for all LabelLens data format adapters."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Adapter unique identifier."""
        pass

    @property
    @abstractmethod
    def supported_extensions(self) -> List[str]:
        """List of file extensions handled by this adapter (e.g. ['.csv', '.tsv'])."""
        pass

    @abstractmethod
    def detect(self, file_path: Union[str, Path], file_bytes: Optional[bytes] = None) -> bool:
        """Check whether this adapter can process the given file."""
        pass

    @abstractmethod
    def load(
        self,
        file_path: Union[str, Path],
        na_values: Optional[Union[str, list]] = None,
        **kwargs
    ) -> pd.DataFrame:
        """Load full dataset into a standardized pandas DataFrame."""
        pass

    def preview(
        self,
        file_path: Union[str, Path],
        n_rows: int = 5,
        **kwargs
    ) -> pd.DataFrame:
        """Efficiently read a small preview without loading the whole file into memory."""
        df = self.load(file_path, **kwargs)
        return df.head(n_rows)

    @abstractmethod
    def export(
        self,
        df: pd.DataFrame,
        out_path: Union[str, Path],
        sanitize: bool = True,
        **kwargs
    ) -> Path:
        """Export dataframe to disk in this adapter's native format."""
        pass

