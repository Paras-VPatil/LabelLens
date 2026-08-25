"""
Dataset Service Wrapper around existing Phase 1 Ingestion Modules.
DOES NOT rewrite existing ML code — directly calls labellens.ingestion.
"""

import uuid
import shutil
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Any
import pandas as pd
import numpy as np

from backend.app.config import settings
from backend.app.models.dataset import DatasetModel, DatasetStatus
from backend.app.services.storage import storage
from labellens.ingestion.loader import DataLoader
from labellens.ingestion.profiler import DataProfiler


class DatasetService:
    """Service wrapper for dataset ingestion, profiling, and validation."""

    def __init__(self):
        self.loader = DataLoader()
        self.profiler = DataProfiler()

    def upload_dataset(
        self,
        file_bytes: bytes,
        filename: str,
        target_column: Optional[str] = None,
        task_type: Optional[str] = None,
        dataset_name: Optional[str] = None,
    ) -> DatasetModel:
        """Save uploaded file, profile properties using Phase 1 Module 1, and register."""
        dataset_id = f"ds-{uuid.uuid4().hex[:8]}"
        name = dataset_name or Path(filename).stem.replace("_", " ").title()

        # Determine extension and save path
        ext = Path(filename).suffix.lower()
        if ext not in [".csv", ".data", ".parquet", ".pq"]:
            raise ValueError(f"Unsupported file format '{ext}'. Must be .csv, .data, or .parquet")

        file_type = "parquet" if "parquet" in ext or "pq" in ext else "csv"
        saved_filename = f"{dataset_id}_{filename}"
        saved_path = settings.UPLOAD_DIR / saved_filename

        with open(saved_path, "wb") as f:
            f.write(file_bytes)

        size_bytes = len(file_bytes)

        # Ingest dataframe using existing Phase 1 DataLoader
        try:
            df = self.loader.load(saved_path)
            X_raw, y_raw = self.loader.split_features_target(df, target_column)
            profile_meta = self.profiler.profile(X_raw, y_raw, dataset_name=name)

            classes_list = [str(c) for c in profile_meta["class_distribution"].keys()]
            detected_task = task_type or profile_meta["task_type"]
            detected_target = target_column or getattr(y_raw, "name", "target")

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

        dataset = DatasetModel(
            id=dataset_id,
            name=display_name,
            filename=path.name,
            file_path=str(path),
            file_type="parquet" if "parquet" in path.suffix else "csv",
            size_bytes=path.stat().st_size,
            target_column=str(detected_target) if detected_target is not None else None,
            task_type=detected_task,
            num_rows=profile_meta["n_samples"],
            num_features=profile_meta["n_features"],
            classes=classes_list,
            class_distribution=profile_meta["class_distribution"],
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

        return {
            "dataset_id": dataset_id,
            "is_valid": len(issues) == 0,
            "num_samples": meta["n_samples"],
            "num_features": meta["n_features"],
            "task_type": meta["task_type"],
            "num_classes": meta["num_classes"],
            "issues": issues,
            "warnings": warnings,
        }

    def load_dataframe(self, dataset: DatasetModel) -> pd.DataFrame:
        """Load tabular DataFrame based on dataset model reference."""
        if dataset.file_path.startswith("builtin:"):
            builtin_key = dataset.file_path.split(":", 1)[1]
            return self.loader.load_builtin_dataset(builtin_key)
        else:
            return self.loader.load(dataset.file_path)


dataset_service = DatasetService()
