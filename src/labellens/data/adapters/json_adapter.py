"""
JSON and JSONL (newline-delimited JSON) DataAdapter.
"""

import json
from pathlib import Path
from typing import Union, Optional, List, Dict, Any
import pandas as pd

from labellens.data.adapters.base import BaseDataAdapter


class JSONAdapter(BaseDataAdapter):
    """Adapter for JSON and JSONL records."""

    @property
    def name(self) -> str:
        return "json"

    @property
    def supported_extensions(self) -> List[str]:
        return [".json", ".jsonl", ".ndjson"]

    def detect(self, file_path: Union[str, Path], file_bytes: Optional[bytes] = None) -> bool:
        path = Path(file_path)
        if path.suffix.lower() in self.supported_extensions:
            return True
        if file_bytes:
            stripped = file_bytes.strip()
            if stripped.startswith(b"{") or stripped.startswith(b"["):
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

        # Try lines=True for JSONL first if extension is jsonl/ndjson
        if path.suffix.lower() in [".jsonl", ".ndjson"]:
            return pd.read_json(path, lines=True, **kwargs)

        # For .json, read and inspect format
        try:
            return pd.read_json(path, **kwargs)
        except Exception:
            # Fallback to reading lines
            return pd.read_json(path, lines=True, **kwargs)

    def preview(
        self,
        file_path: Union[str, Path],
        n_rows: int = 5,
        **kwargs
    ) -> pd.DataFrame:
        path = Path(file_path)
        if path.suffix.lower() in [".jsonl", ".ndjson"]:
            return pd.read_json(path, lines=True, nrows=n_rows, **kwargs)
        df = self.load(file_path, **kwargs)
        return df.head(n_rows)

    def export(
        self,
        df: pd.DataFrame,
        out_path: Union[str, Path],
        sanitize: bool = True,
        orient: str = "records",
        lines: bool = False,
        **kwargs
    ) -> Path:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix.lower() in [".jsonl", ".ndjson"] or lines:
            df.to_json(out, orient="records", lines=True, **kwargs)
        else:
            df.to_json(out, orient=orient, indent=2, **kwargs)
        return out

