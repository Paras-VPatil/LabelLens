"""
CSV and Delimited Text DataAdapter (CSV, TSV, custom delimiters).
Supports auto-delimiter sniffing, multiple character encodings, and formula injection sanitization.
"""

import csv
from pathlib import Path
from typing import Union, Optional, List, Dict, Any
import pandas as pd

from labellens.data.adapters.base import BaseDataAdapter


def sanitize_formula_injection(df: pd.DataFrame) -> pd.DataFrame:
    """Sanitize cells that start with formula trigger characters (=, +, -, @, tab, cr)."""
    df_clean = df.copy()
    trigger_chars = ("=", "+", "-", "@", "\t", "\r")
    for col in df_clean.select_dtypes(include=["object", "string"]).columns:
        df_clean[col] = df_clean[col].apply(
            lambda v: f"'{v}" if isinstance(v, str) and v.startswith(trigger_chars) else v
        )
    return df_clean


class CSVAdapter(BaseDataAdapter):
    """Adapter for comma, tab, semicolon, and pipe delimited text files."""

    @property
    def name(self) -> str:
        return "csv_tsv"

    @property
    def supported_extensions(self) -> List[str]:
        return [".csv", ".tsv", ".txt", ".data"]

    def detect(self, file_path: Union[str, Path], file_bytes: Optional[bytes] = None) -> bool:
        path = Path(file_path)
        ext = path.suffix.lower()
        if ext in self.supported_extensions:
            return True
        if file_bytes:
            # Check for non-binary text
            if b"\x00" not in file_bytes[:1024]:
                return True
        return False

    def _detect_encoding_and_delimiter(self, path: Path) -> tuple[str, str]:
        """Sniff file encoding and delimiter automatically."""
        encodings = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]
        sample_bytes = b""
        used_encoding = "utf-8"

        with open(path, "rb") as f:
            sample_bytes = f.read(8192)

        for enc in encodings:
            try:
                sample_text = sample_bytes.decode(enc)
                used_encoding = enc
                break
            except UnicodeDecodeError:
                continue

        # Guess delimiter from suffix first
        delimiter = ","
        if path.suffix.lower() == ".tsv":
            delimiter = "\t"
        else:
            try:
                sniffer = csv.Sniffer()
                dialect = sniffer.sniff(sample_text[:4096], delimiters=[",", "\t", ";", "|"])
                delimiter = dialect.delimiter
            except Exception:
                # Fallback: count candidate delimiters in first 5 lines
                lines = sample_text.splitlines()[:5]
                counts = {d: sum(line.count(d) for line in lines) for d in [",", "\t", ";", "|"]}
                best = max(counts, key=counts.get)
                if counts[best] > 0:
                    delimiter = best

        return used_encoding, delimiter

    def load(
        self,
        file_path: Union[str, Path],
        na_values: Optional[Union[str, list]] = None,
        sep: Optional[str] = None,
        header: Optional[Union[int, str]] = "infer",
        names: Optional[list] = None,
        **kwargs
    ) -> pd.DataFrame:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        encoding, detected_sep = self._detect_encoding_and_delimiter(path)
        actual_sep = sep or detected_sep

        return pd.read_csv(
            path,
            sep=actual_sep,
            encoding=encoding,
            na_values=na_values or ["?", " ?", "nan", "NaN", "null", "None", ""],
            skipinitialspace=True,
            header=header,
            names=names,
            **kwargs
        )

    def preview(
        self,
        file_path: Union[str, Path],
        n_rows: int = 5,
        **kwargs
    ) -> pd.DataFrame:
        path = Path(file_path)
        encoding, detected_sep = self._detect_encoding_and_delimiter(path)
        return pd.read_csv(
            path,
            sep=detected_sep,
            encoding=encoding,
            nrows=n_rows,
            skipinitialspace=True,
            **kwargs
        )

    def export(
        self,
        df: pd.DataFrame,
        out_path: Union[str, Path],
        sanitize: bool = True,
        sep: str = ",",
        **kwargs
    ) -> Path:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        export_df = sanitize_formula_injection(df) if sanitize else df
        export_df.to_csv(out, sep=sep, index=False, encoding="utf-8", **kwargs)
        return out

