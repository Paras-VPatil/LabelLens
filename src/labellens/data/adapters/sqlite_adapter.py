"""
SQLite DataAdapter for database files (.sqlite, .sqlite3, .db).
"""

from pathlib import Path
from typing import Union, Optional, List, Dict, Any
import sqlite3
import pandas as pd

from labellens.data.adapters.base import BaseDataAdapter


class SQLiteAdapter(BaseDataAdapter):
    """Adapter for SQLite database files."""

    SQLITE_HEADER = b"SQLite format 3\x00"

    @property
    def name(self) -> str:
        return "sqlite"

    @property
    def supported_extensions(self) -> List[str]:
        return [".sqlite", ".sqlite3", ".db"]

    def detect(self, file_path: Union[str, Path], file_bytes: Optional[bytes] = None) -> bool:
        path = Path(file_path)
        if path.suffix.lower() in self.supported_extensions:
            return True
        if file_bytes and file_bytes.startswith(self.SQLITE_HEADER):
            return True
        return False

    def _get_first_table_name(self, conn: sqlite3.Connection) -> str:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name ASC LIMIT 1;"
        )
        row = cursor.fetchone()
        if not row:
            raise ValueError("SQLite database contains no user tables.")
        return row[0]

    def load(
        self,
        file_path: Union[str, Path],
        table_name: Optional[str] = None,
        **kwargs
    ) -> pd.DataFrame:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        conn = sqlite3.connect(path)
        try:
            target_table = table_name or self._get_first_table_name(conn)
            # Use parametrized query or safe identifier
            df = pd.read_sql_query(f'SELECT * FROM "{target_table}"', conn)
            return df
        finally:
            conn.close()

    def preview(
        self,
        file_path: Union[str, Path],
        n_rows: int = 5,
        table_name: Optional[str] = None,
        **kwargs
    ) -> pd.DataFrame:
        path = Path(file_path)
        conn = sqlite3.connect(path)
        try:
            target_table = table_name or self._get_first_table_name(conn)
            df = pd.read_sql_query(f'SELECT * FROM "{target_table}" LIMIT {int(n_rows)}', conn)
            return df
        finally:
            conn.close()

    def export(
        self,
        df: pd.DataFrame,
        out_path: Union[str, Path],
        table_name: str = "dataset",
        sanitize: bool = True,
        **kwargs
    ) -> Path:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(out)
        try:
            df.to_sql(table_name, conn, if_exists="replace", index=False)
            return out
        finally:
            conn.close()

