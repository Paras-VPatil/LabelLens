"""
Thread-safe in-memory and disk metadata storage for Datasets, Jobs, and Results.
"""

import json
import threading
from typing import Dict, List, Optional, Any
from pathlib import Path
from backend.app.models.dataset import DatasetModel, DatasetStatus
from backend.app.models.job import JobModel, JobStatus, JobStage, JobStep
from backend.app.config import settings


class StorageManager:
    """Thread-safe state repository for LabelLens backend."""

    def __init__(self):
        self._lock = threading.RLock()
        self._datasets: Dict[str, DatasetModel] = {}
        self._jobs: Dict[str, JobModel] = {}
        self._results: Dict[str, Any] = {}
        self._corrections: Dict[str, List[Dict[str, Any]]] = {}
        self._state_file = settings.STORAGE_DIR / "state.json"
        self._initialize_builtins()
        self._load_state()

    def _persist_state(self):
        try:
            state_data = {
                "datasets": {k: v.model_dump() for k, v in self._datasets.items()},
                "jobs": {k: v.model_dump() for k, v in self._jobs.items()},
                "results": self._results,
                "corrections": self._corrections,
            }
            with open(self._state_file, "w", encoding="utf-8") as f:
                json.dump(state_data, f, default=str)
        except Exception:
            pass

    def _load_state(self):
        if self._state_file.exists():
            try:
                with open(self._state_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    for k, v in data.get("datasets", {}).items():
                        try:
                            self._datasets[k] = DatasetModel(**v)
                        except Exception:
                            pass
                    for k, v in data.get("jobs", {}).items():
                        try:
                            self._jobs[k] = JobModel(**v)
                        except Exception:
                            pass
                    self._results.update(data.get("results", {}))
                    self._corrections.update(data.get("corrections", {}))
            except Exception:
                pass

    def _initialize_builtins(self):
        """Pre-populate built-in datasets so they can be immediately used."""
        # 1. Breast Cancer Wisconsin
        self._datasets["ds-breast-cancer"] = DatasetModel(
            id="ds-breast-cancer",
            name="Breast Cancer Wisconsin",
            filename="breast_cancer.csv",
            file_path="builtin:breast_cancer",
            file_type="builtin",
            size_bytes=124538,
            target_column="target",
            task_type="binary",
            num_rows=569,
            num_features=30,
            classes=["0", "1"],
            class_distribution={"0": 212, "1": 357},
            created_at="2026-08-25T12:00:00Z",
            status=DatasetStatus.READY,
        )

        # 2. Wine Classification
        self._datasets["ds-wine"] = DatasetModel(
            id="ds-wine",
            name="Wine Classification",
            filename="wine.csv",
            file_path="builtin:wine",
            file_type="builtin",
            size_bytes=84236,
            target_column="target",
            task_type="multiclass",
            num_rows=178,
            num_features=13,
            classes=["0", "1", "2"],
            class_distribution={"0": 59, "1": 71, "2": 48},
            created_at="2026-08-25T12:00:00Z",
            status=DatasetStatus.READY,
        )

        # 3. Adult Income Census
        self._datasets["ds-adult"] = DatasetModel(
            id="ds-adult",
            name="Adult Income Census",
            filename="adult.data",
            file_path="builtin:adult",
            file_type="builtin",
            size_bytes=3974305,
            target_column="income",
            task_type="binary",
            num_rows=32561,
            num_features=14,
            classes=["<=50K", ">50K"],
            class_distribution={"<=50K": 24720, ">50K": 7841},
            created_at="2026-08-25T12:00:00Z",
            status=DatasetStatus.READY,
        )

    # ------------------ Dataset Operations ------------------
    def save_dataset(self, dataset: DatasetModel) -> DatasetModel:
        with self._lock:
            self._datasets[dataset.id] = dataset
            self._persist_state()
            return dataset

    def get_dataset(self, dataset_id: str) -> Optional[DatasetModel]:
        with self._lock:
            return self._datasets.get(dataset_id)

    def list_datasets(self) -> List[DatasetModel]:
        with self._lock:
            return list(self._datasets.values())

    def delete_dataset(self, dataset_id: str) -> bool:
        with self._lock:
            if dataset_id in self._datasets:
                del self._datasets[dataset_id]
                self._persist_state()
                return True
            return False

    # ------------------ Job Operations ------------------
    def save_job(self, job: JobModel) -> JobModel:
        with self._lock:
            self._jobs[job.id] = job
            self._persist_state()
            return job

    def get_job(self, job_id: str) -> Optional[JobModel]:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self, dataset_id: Optional[str] = None) -> List[JobModel]:
        with self._lock:
            jobs = list(self._jobs.values())
            if dataset_id:
                jobs = [j for j in jobs if j.dataset_id == dataset_id]
            # Order newest first
            jobs.sort(key=lambda j: j.created_at, reverse=True)
            return jobs

    # ------------------ Results Operations ------------------
    def save_results(self, result_id: str, results: Dict[str, Any]):
        with self._lock:
            self._results[result_id] = results
            self._persist_state()

    def get_results(self, result_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._results.get(result_id)

    # ------------------ Corrections Operations ------------------
    def save_correction(self, job_id: str, correction: Dict[str, Any]):
        with self._lock:
            if not hasattr(self, "_corrections"):
                self._corrections = {}
            if job_id not in self._corrections:
                self._corrections[job_id] = []
            self._corrections[job_id].append(correction)
            self._persist_state()

    def get_corrections(self, job_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            if not hasattr(self, "_corrections"):
                self._corrections = {}
            return self._corrections.get(job_id, [])


# Global storage instance
storage = StorageManager()
