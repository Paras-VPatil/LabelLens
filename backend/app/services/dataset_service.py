"""
Dataset Service Wrapper around existing Ingestion Modules.
Provides secure multi-format dataset ingestion, file-type sniffing, profiling, and validation.
"""

import uuid
import shutil
import io
import mimetypes
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Any
import pandas as pd
import numpy as np

from backend.app.config import settings
from backend.app.models.dataset import DatasetModel, DatasetStatus
from backend.app.services.storage import storage
from labellens.ingestion.loader import DataLoader
from labellens.ingestion.profiler import DataProfiler
from labellens.data.adapters.registry import registry


class DatasetSecurityError(ValueError):
    """Raised when an uploaded file violates security or integrity rules."""
    pass


class DatasetService:
    """Service wrapper for dataset ingestion, profiling, and validation."""

    SUPPORTED_EXTENSIONS = {
        ".csv": "csv",
        ".tsv": "tsv",
        ".txt": "csv",
        ".data": "csv",
        ".json": "json",
        ".jsonl": "jsonl",
        ".ndjson": "jsonl",
        ".parquet": "parquet",
        ".pq": "parquet",
        ".sqlite": "sqlite",
        ".sqlite3": "sqlite",
        ".db": "sqlite",
        ".zip": "image_zip",
    }

    def __init__(self):
        self.loader = DataLoader()
        self.profiler = DataProfiler()
        self._df_cache: OrderedDict[str, pd.DataFrame] = OrderedDict()

    def _validate_file_security(self, file_bytes: bytes, filename: str, ext: str):
        """Validate uploaded file for malicious patterns, magic numbers, and size limits."""
        # 1. Size check
        max_size = getattr(settings, "MAX_UPLOAD_SIZE_BYTES", 100 * 1024 * 1024)
        if len(file_bytes) > max_size:
            raise DatasetSecurityError(
                f"File size exceeds maximum allowed limit of {max_size // (1024 * 1024)} MB."
            )

        if len(file_bytes) == 0:
            raise DatasetSecurityError("Uploaded file is empty.")

        # 2. Executable / binary payload check
        header_4 = file_bytes[:4]
        if header_4.startswith(b"MZ"):  # Windows PE executable / DLL
            raise DatasetSecurityError("Executable files (.exe, .dll) are strictly prohibited.")
        if header_4.startswith(b"\x7fELF"):  # Linux ELF executable
            raise DatasetSecurityError("ELF binary files are strictly prohibited.")
        if header_4 in (b"\xca\xfe\xba\xbe", b"\xce\xfa\xed\xfe", b"\xcf\xfa\xed\xfe"):  # Mach-O
            raise DatasetSecurityError("Mach-O binary files are strictly prohibited.")

        # 3. Format-specific magic checks
        if ext in [".parquet", ".pq"]:
            if header_4 != b"PAR1":
                raise DatasetSecurityError("Invalid Parquet file: missing 'PAR1' magic header.")
        elif ext in [".sqlite", ".sqlite3", ".db"]:
            if not file_bytes.startswith(b"SQLite format 3\x00"):
                raise DatasetSecurityError("Invalid SQLite file: missing 'SQLite format 3' magic header.")
        elif ext == ".zip":
            if header_4 != b"PK\x03\x04":
                raise DatasetSecurityError("Invalid ZIP archive: missing 'PK' magic header.")
            if not zipfile.is_zipfile(io.BytesIO(file_bytes)):
                raise DatasetSecurityError("Uploaded ZIP archive is corrupted or invalid.")
        elif ext in [".csv", ".tsv", ".txt", ".data", ".json", ".jsonl", ".ndjson"]:
            # Text formats should not contain null bytes
            sample = file_bytes[:4096]
            if b"\x00" in sample:
                raise DatasetSecurityError(
                    f"File '{filename}' contains binary null bytes; expected valid text data."
                )

    def upload_dataset(
        self,
        file_bytes: bytes,
        filename: str,
        target_column: Optional[str] = None,
        task_type: Optional[str] = None,
        dataset_name: Optional[str] = None,
    ) -> DatasetModel:
        """Save uploaded file, profile properties, and register with security verification."""
        dataset_id = f"ds-{uuid.uuid4().hex[:8]}"
        name = dataset_name or Path(filename).stem.replace("_", " ").title()

        # Determine extension and validate
        ext = Path(filename).suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            supported_str = ", ".join(sorted(self.SUPPORTED_EXTENSIONS.keys()))
            raise ValueError(f"Unsupported file format '{ext}'. Supported: {supported_str}")

        # Security validation
        self._validate_file_security(file_bytes, filename, ext)

        file_type = self.SUPPORTED_EXTENSIONS[ext]
        saved_filename = f"{dataset_id}_{filename}"
        saved_path = settings.UPLOAD_DIR / saved_filename

        with open(saved_path, "wb") as f:
            f.write(file_bytes)

        size_bytes = len(file_bytes)

        # Ingest dataframe using format-aware DataLoader
        try:
            df = self.loader.load(saved_path)
            X_raw, y_raw = self.loader.split_features_target(df, target_column)
            profile_meta = self.profiler.profile(X_raw, y_raw, dataset_name=name)

            classes_list = [str(c) for c in profile_meta["class_distribution"].keys()]
            detected_task = task_type or profile_meta["task_type"]
            detected_target = target_column or getattr(y_raw, "name", "target")

            # Pre-compute distribution previews for candidate columns
            column_distributions = {}
            for col in df.columns:
                try:
                    if df[col].nunique(dropna=False) <= 50:
                        vc = df[col].value_counts(dropna=False).head(30)
                        column_distributions[str(col)] = {str(k): int(v) for k, v in vc.items()}
                except Exception:
                    pass

            dataset = DatasetModel(
                id=dataset_id,
                name=name,
                filename=filename,
                file_path=str(saved_path),
                file_type=file_type,
                size_bytes=size_bytes,
                target_column=str(detected_target) if detected_target is not None else None,
                task_type=detected_task,
                num_rows=profile_meta["n_samples"],
                num_features=profile_meta["n_features"],
                classes=classes_list,
                class_distribution=profile_meta["class_distribution"],
                column_distributions=column_distributions,
                numeric_columns=profile_meta["numeric_columns"],
                categorical_columns=profile_meta["categorical_columns"],
                missing_values_per_column=profile_meta["missing_values_per_column"],
                total_missing_cells=profile_meta["total_missing_cells"],
                status=DatasetStatus.READY,
            )
        except Exception as e:
            dataset = DatasetModel(
                id=dataset_id,
                name=name,
                filename=filename,
                file_path=str(saved_path),
                file_type=file_type,
                size_bytes=size_bytes,
                target_column=target_column,
                task_type=task_type,
                status=DatasetStatus.ERROR,
                error_message=str(e),
            )

        return storage.save_dataset(dataset)

    def register_from_path(
        self,
        file_path: str,
        name: Optional[str] = None,
        target_column: Optional[str] = None,
        task_type: Optional[str] = None,
    ) -> DatasetModel:
        """Register a dataset already on disk."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        dataset_id = f"ds-{uuid.uuid4().hex[:8]}"
        display_name = name or path.stem.replace("_", " ").title()

        df = self.loader.load(path)
        X_raw, y_raw = self.loader.split_features_target(df, target_column)
        profile_meta = self.profiler.profile(X_raw, y_raw, dataset_name=display_name)

        classes_list = [str(c) for c in profile_meta["class_distribution"].keys()]
        detected_task = task_type or profile_meta["task_type"]
        detected_target = target_column or getattr(y_raw, "name", "target")

        ext = path.suffix.lower()
        file_type = self.SUPPORTED_EXTENSIONS.get(ext, "csv")

        column_distributions = {}
        for col in df.columns:
            try:
                if df[col].nunique(dropna=False) <= 50:
                    vc = df[col].value_counts(dropna=False).head(30)
                    column_distributions[str(col)] = {str(k): int(v) for k, v in vc.items()}
            except Exception:
                pass

        dataset = DatasetModel(
            id=dataset_id,
            name=display_name,
            filename=path.name,
            file_path=str(path),
            file_type=file_type,
            size_bytes=path.stat().st_size,
            target_column=str(detected_target) if detected_target is not None else None,
            task_type=detected_task,
            num_rows=profile_meta["n_samples"],
            num_features=profile_meta["n_features"],
            classes=classes_list,
            class_distribution=profile_meta["class_distribution"],
            column_distributions=column_distributions,
            numeric_columns=profile_meta["numeric_columns"],
            categorical_columns=profile_meta["categorical_columns"],
            missing_values_per_column=profile_meta["missing_values_per_column"],
            total_missing_cells=profile_meta["total_missing_cells"],
            status=DatasetStatus.READY,
        )
        return storage.save_dataset(dataset)

    def get_dataset(self, dataset_id: str) -> Optional[DatasetModel]:
        """Fetch dataset metadata by ID."""
        return storage.get_dataset(dataset_id)

    def list_datasets(self) -> List[DatasetModel]:
        """List all registered datasets."""
        return storage.list_datasets()

    def delete_dataset(self, dataset_id: str) -> bool:
        """Delete dataset and remove local storage file."""
        dataset = storage.get_dataset(dataset_id)
        if not dataset:
            return False

        # If it was an uploaded file, delete physical file
        if dataset.file_type != "builtin":
            path = Path(dataset.file_path)
            if path.exists() and settings.UPLOAD_DIR in path.parents:
                path.unlink(missing_ok=True)

        return storage.delete_dataset(dataset_id)

    def validate_dataset(self, dataset_id: str) -> Dict[str, Any]:
        """Audit dataset quality, row counts, and check for fatal errors."""
        import datetime

        dataset = storage.get_dataset(dataset_id)
        if not dataset:
            raise ValueError(f"Dataset '{dataset_id}' not found.")

        df = self.load_dataframe(dataset)
        X_raw, y_raw = self.loader.split_features_target(df, dataset.target_column)
        meta = self.profiler.profile(X_raw, y_raw, dataset_name=dataset.name)

        issues = []
        warnings = []

        if meta["n_samples"] < 10:
            issues.append(f"Insufficient samples: dataset contains only {meta['n_samples']} rows (minimum 10 required).")
        if meta["num_classes"] < 2:
            issues.append(f"Target contains only {meta['num_classes']} unique class. Classification requires at least 2 classes.")
        if meta["total_missing_cells"] > 0:
            warnings.append(f"Found {meta['total_missing_cells']} missing values across features. Automatic imputation will be applied.")
        if meta["n_duplicates"] > 0:
            warnings.append(f"Found {meta['n_duplicates']} duplicate rows.")

        from datetime import datetime, timezone
        raw_dist = meta.get("target_distribution") or meta.get("class_distribution") or {}
        target_distribution = {str(k): int(v) for k, v in raw_dist.items()}

        return {
            "dataset_id": dataset_id,
            "is_valid": len(issues) == 0,
            "num_samples": meta["n_samples"],
            "num_features": meta["n_features"],
            "task_type": meta["task_type"],
            "num_classes": meta["num_classes"],
            "target_distribution": target_distribution,
            "missing_cells": int(meta.get("total_missing_cells", 0)),
            "issues": issues,
            "warnings": warnings,
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }

    def get_dataframe_cached(self, dataset: DatasetModel) -> pd.DataFrame:
        """Load DataFrame from bounded in-memory cache (do NOT mutate returned frame)."""
        cache_key = f"{dataset.id}:{dataset.file_path}"
        if cache_key in self._df_cache:
            self._df_cache.move_to_end(cache_key)
            return self._df_cache[cache_key]

        if dataset.file_path.startswith("builtin:"):
            builtin_key = dataset.file_path.split(":", 1)[1]
            df = self.loader.load_builtin_dataset(builtin_key)
        else:
            df = self.loader.load(dataset.file_path)

        self._df_cache[cache_key] = df
        self._df_cache.move_to_end(cache_key)
        while len(self._df_cache) > 3:
            self._df_cache.popitem(last=False)
        return df

    def load_dataframe(self, dataset: DatasetModel) -> pd.DataFrame:
        """Load tabular DataFrame copy based on dataset model reference."""
        return self.get_dataframe_cached(dataset).copy()

    def get_image_bytes(self, dataset: DatasetModel, sample_index: int) -> Tuple[bytes, str]:
        """Read original image bytes and MIME type for an image_zip dataset row."""
        if dataset.file_type != "image_zip":
            raise ValueError("Dataset is not an image archive.")
        df = self.get_dataframe_cached(dataset)
        relpaths = df.attrs.get("image_relpaths") or []
        if not (0 <= sample_index < len(relpaths)):
            raise IndexError(f"Image index {sample_index} out of range.")
        member_name = relpaths[sample_index]
        with zipfile.ZipFile(dataset.file_path, "r") as zf:
            raw = zf.read(member_name)
        mime, _ = mimetypes.guess_type(member_name)
        return raw, mime or "application/octet-stream"


    def profile_target_column(self, dataset: DatasetModel, target_column: str) -> Dict[str, Any]:
        """Dynamically profile a chosen target column, compute its value distribution and infer task type."""
        df = self.load_dataframe(dataset)
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataset columns.")

        series = df[target_column]
        n_unique = series.nunique(dropna=False)
        vc = series.value_counts(dropna=False).head(50)
        class_dist = {str(k): int(v) for k, v in vc.items()}

        is_numeric = pd.api.types.is_numeric_dtype(series)
        if is_numeric and n_unique > 20 and pd.api.types.is_float_dtype(series):
            task_type = "regression"
        elif n_unique == 2:
            task_type = "binary"
        else:
            task_type = "multiclass"

        return {
            "dataset_id": dataset.id,
            "target_column": target_column,
            "classes": [str(c) for c in class_dist.keys()],
            "class_distribution": class_dist,
            "task_type": task_type,
            "n_unique": n_unique,
            "is_numeric": bool(is_numeric),
            "missing_count": int(series.isna().sum()),
        }


dataset_service = DatasetService()
