"""
Parquet DataAdapter for columnar storage.
"""

from pathlib import Path
from typing import Union, Optional, List, Dict, Any
import pandas as pd

from labellens.data.adapters.base import BaseDataAdapter


class ParquetAdapter(BaseDataAdapter):
    """Adapter for Apache Parquet files."""

    @property
    def name(self) -> str:
        return "parquet"

    @property
    def supported_extensions(self) -> List[str]:
        return [".parquet", ".pq"]

    def detect(self, file_path: Union[str, Path], file_bytes: Optional[bytes] = None) -> bool:
        path = Path(file_path)
        if path.suffix.lower() in self.supported_extensions:
            return True
        if file_bytes and file_bytes[:4] == b"PAR1":
            return True
        return False

    def load(
        self,
        file_path: Union[str, Path],
        na_values: Optional[Union[str, list]] = None,
        **kwargs
    ) -> pd.DataFrame:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        return pd.read_parquet(path, **kwargs)

    def preview(
        self,
        file_path: Union[str, Path],
        n_rows: int = 5,
        **kwargs
    ) -> pd.DataFrame:
        df = self.load(file_path, **kwargs)
        return df.head(n_rows)

    def export(
        self,
        df: pd.DataFrame,
        out_path: Union[str, Path],
        sanitize: bool = True,
        **kwargs
    ) -> Path:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out, index=False, **kwargs)
        return out

