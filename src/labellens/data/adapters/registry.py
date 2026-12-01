"""
Adapter Registry coordinating format adapters for multi-format ingestion.
"""

from pathlib import Path
from typing import Union, Optional, List, Dict
import pandas as pd

from labellens.data.adapters.base import BaseDataAdapter
from labellens.data.adapters.csv_adapter import CSVAdapter
from labellens.data.adapters.json_adapter import JSONAdapter
from labellens.data.adapters.parquet_adapter import ParquetAdapter
from labellens.data.adapters.sqlite_adapter import SQLiteAdapter
from labellens.data.adapters.text_adapter import TextAdapter
from labellens.data.adapters.image_adapter import ImageFolderAdapter


class AdapterRegistry:
    """Registry managing available data adapters."""

    def __init__(self):
        self._adapters: List[BaseDataAdapter] = [
            CSVAdapter(),
            JSONAdapter(),
            ParquetAdapter(),
            SQLiteAdapter(),
            TextAdapter(),
            ImageFolderAdapter(),
        ]

    def register_adapter(self, adapter: BaseDataAdapter):
        """Register a new custom DataAdapter."""
        self._adapters.insert(0, adapter)

    def get_adapter(
        self,
        file_path: Union[str, Path],
        file_bytes: Optional[bytes] = None
    ) -> BaseDataAdapter:
        """Find the first adapter capable of handling the target file."""
        for adapter in self._adapters:
            if adapter.detect(file_path, file_bytes):
                return adapter
        # Fallback to CSV adapter as default text reader
        return self._adapters[0]

    def load(
        self,
        file_path: Union[str, Path],
        file_bytes: Optional[bytes] = None,
        **kwargs
    ) -> pd.DataFrame:
        """Automatically detect format and load DataFrame."""
        adapter = self.get_adapter(file_path, file_bytes)
        return adapter.load(file_path, **kwargs)


# Global adapter registry
registry = AdapterRegistry()
