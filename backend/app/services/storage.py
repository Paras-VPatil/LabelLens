"""
Thread-safe persistent storage for Datasets, Jobs, Results, and Large Arrays.
Backed by SQLite (WAL mode) and compressed NumPy/Parquet binary artifact storage.
"""

import os
import json
import threading
import logging
from collections import OrderedDict
from typing import Dict, List, Optional, Any
from pathlib import Path
import numpy as np

from backend.app.models.dataset import DatasetModel, DatasetStatus
from backend.app.models.job import JobModel, JobStatus, JobStage, JobStep
from backend.app.config import settings
from backend.app.db.database import get_db_connection, db_session, init_db, DB_PATH
from labellens.correction.versioning import DatasetVersionManager
from labellens.correction.audit_logger import AuditLogger

logger = logging.getLogger(__name__)


class StorageManager:
    """Thread-safe, SQLite-backed state repository for LabelLens backend."""

    def __init__(self, db_path: Optional[Path] = None):
        self._lock = threading.RLock()
        self._db_path = db_path or DB_PATH
        self._artifacts_dir = settings.STORAGE_DIR / "artifacts"
        self._artifacts_dir.mkdir(parents=True, exist_ok=True)
        
        # In-memory caches for fast hot-path retrieval
        self._version_managers: Dict[str, DatasetVersionManager] = {}
        self._audit_loggers: Dict[str, AuditLogger] = {}
        self._job_arrays_cache: Dict[str, Dict[str, Any]] = {}
        self._benchmark_cache: Dict[str, Dict[str, Any]] = {}
        self._benchmark_baseline_cache: Dict[str, Dict[str, float]] = {}
        self._results_cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._results_summary_cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()

        # Initialize SQLite schema
        init_db(self._db_path)
        
        # Migrate state.json if present
        self._migrate_legacy_state()
        
        # Populate built-in benchmark datasets
        self._initialize_builtins()

    def _migrate_legacy_state(self):
        """Migrate legacy state.json into SQLite if database is fresh."""
        legacy_state_file = settings.STORAGE_DIR / "state.json"
        if not legacy_state_file.exists():
            return

        try:
            with db_session(self._db_path) as conn:
                count = conn.execute("SELECT COUNT(*) FROM datasets").fetchone()[0]
                if count > 0:
                    return  # Already migrated

                with open(legacy_state_file, "r", encoding="utf-8") as f:
                    data = json.load(f)

                # Migrate datasets
                for ds_data in data.get("datasets", {}).values():
                    conn.execute("""
                        INSERT OR REPLACE INTO datasets (
                            id, name, filename, file_path, file_type, size_bytes,
                            target_column, task_type, num_rows, num_features,
                            classes, class_distribution, created_at, status
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        ds_data["id"], ds_data["name"], ds_data["filename"], ds_data["file_path"],
                        ds_data["file_type"], ds_data["size_bytes"], ds_data["target_column"],
                        ds_data["task_type"], ds_data["num_rows"], ds_data["num_features"],
                        json.dumps(ds_data.get("classes", [])),
                        json.dumps(ds_data.get("class_distribution", {})),
                        ds_data["created_at"], ds_data["status"]
                    ))

                # Migrate jobs
                for j_data in data.get("jobs", {}).values():
                    conn.execute("""
                        INSERT OR REPLACE INTO jobs (
                            id, dataset_id, dataset_name, status, stage, progress_pct,
                            current_step, steps, config, created_at, started_at,
                            completed_at, duration_seconds, result_id, error, execution_logs
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        j_data["id"], j_data["dataset_id"], j_data["dataset_name"],
                        j_data["status"], j_data["stage"], j_data.get("progress_pct", 0),
                        j_data["current_step"],
                        json.dumps(j_data.get("steps", [])),
                        json.dumps(j_data.get("config", {})),
                        j_data["created_at"], j_data.get("started_at"),
                        j_data.get("completed_at"), j_data.get("duration_seconds"),
                        j_data.get("result_id"), j_data.get("error"),
                        json.dumps(j_data.get("execution_logs", []))
                    ))

                # Migrate results
                for res_id, res_val in data.get("results", {}).items():
                    job_id = res_val.get("job_id", "")
                    conn.execute("""
                        INSERT OR REPLACE INTO results (result_id, job_id, data_json, created_at)
                        VALUES (?, ?, ?, ?)
                    """, (res_id, job_id, json.dumps(res_val), res_val.get("created_at", "")))

                # Migrate corrections
                for j_id, corr_list in data.get("corrections", {}).items():
                    for c in corr_list:
                        conn.execute("""
                            INSERT INTO corrections (
                                job_id, record_id, original_label, corrected_label,
                                action, reviewer, timestamp, notes, confidence, priority_score
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """, (
                            j_id,
                            str(c.get("record_id", "")),
                            str(c.get("original_label", "")),
                            str(c.get("corrected_label", "")),
                            str(c.get("action", c.get("status", "relabel"))),
                            str(c.get("reviewer", c.get("reviewer_id", "human_reviewer"))),
                            str(c.get("timestamp", c.get("corrected_at", ""))),
                            str(c.get("notes", c.get("reason", ""))),
                            c.get("confidence"),
                            c.get("priority_score"),
                        ))
        except Exception as e:
            logger.warning(f"Error migrating legacy state.json: {e}")

    def _initialize_builtins(self):
        """Ensure standard benchmark datasets exist in the database."""
        builtins = [
            DatasetModel(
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
            ),
            DatasetModel(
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
            ),
            DatasetModel(
                id="ds-adult",
                name="Adult Income Census",
                filename="adult.csv",
                file_path="builtin:adult",
                file_type="builtin",
                size_bytes=3974582,
                target_column="target",
                task_type="binary",
                num_rows=32561,
                num_features=14,
                classes=["<=50K", ">50K"],
                class_distribution={"<=50K": 24720, ">50K": 7841},
                created_at="2026-08-25T12:00:00Z",
                status=DatasetStatus.READY,
            ),
        ]
        with self._lock:
            for b in builtins:
                if not self.get_dataset(b.id):
                    self.save_dataset(b)

    # ------------------ Dataset Operations ------------------
    def save_dataset(self, dataset: DatasetModel) -> DatasetModel:
        with self._lock:
            with db_session(self._db_path) as conn:
                conn.execute("""
                    INSERT INTO datasets (
                        id, name, filename, file_path, file_type, size_bytes,
                        target_column, task_type, num_rows, num_features,
                        classes, class_distribution, created_at, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        name = excluded.name,
                        filename = excluded.filename,
                        file_path = excluded.file_path,
                        file_type = excluded.file_type,
                        size_bytes = excluded.size_bytes,
                        target_column = excluded.target_column,
                        task_type = excluded.task_type,
                        num_rows = excluded.num_rows,
                        num_features = excluded.num_features,
                        classes = excluded.classes,
                        class_distribution = excluded.class_distribution,
                        status = excluded.status
                """, (
                    dataset.id, dataset.name, dataset.filename, dataset.file_path,
                    dataset.file_type, dataset.size_bytes, dataset.target_column,
                    dataset.task_type, dataset.num_rows, dataset.num_features,
                    json.dumps(dataset.classes),
                    json.dumps(dataset.class_distribution),
                    dataset.created_at, dataset.status.value if hasattr(dataset.status, "value") else str(dataset.status)
                ))
            return dataset

    def get_dataset(self, dataset_id: str) -> Optional[DatasetModel]:
        with self._lock:
            with db_session(self._db_path) as conn:
                row = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
                if not row:
                    return None
                return DatasetModel(
                    id=row["id"],
                    name=row["name"],
                    filename=row["filename"],
                    file_path=row["file_path"],
                    file_type=row["file_type"],
                    size_bytes=row["size_bytes"],
                    target_column=row["target_column"],
                    task_type=row["task_type"],
                    num_rows=row["num_rows"],
                    num_features=row["num_features"],
                    classes=json.loads(row["classes"]),
                    class_distribution=json.loads(row["class_distribution"]),
                    created_at=row["created_at"],
                    status=DatasetStatus(row["status"]),
                )

    def list_datasets(self) -> List[DatasetModel]:
        with self._lock:
            with db_session(self._db_path) as conn:
                rows = conn.execute("SELECT * FROM datasets ORDER BY created_at DESC").fetchall()
                results = []
                for row in rows:
                    results.append(DatasetModel(
                        id=row["id"],
                        name=row["name"],
                        filename=row["filename"],
                        file_path=row["file_path"],
                        file_type=row["file_type"],
                        size_bytes=row["size_bytes"],
                        target_column=row["target_column"],
                        task_type=row["task_type"],
                        num_rows=row["num_rows"],
                        num_features=row["num_features"],
                        classes=json.loads(row["classes"]),
                        class_distribution=json.loads(row["class_distribution"]),
                        created_at=row["created_at"],
                        status=DatasetStatus(row["status"]),
                    ))
                return results

    def delete_dataset(self, dataset_id: str) -> bool:
        with self._lock:
            with db_session(self._db_path) as conn:
                cursor = conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
                return cursor.rowcount > 0

    # ------------------ Job Operations ------------------
    def save_job(self, job: JobModel) -> JobModel:
        with self._lock:
            steps_json = json.dumps([s.model_dump() if hasattr(s, "model_dump") else s for s in job.steps])
            logs_json = json.dumps(job.execution_logs)
            config_json = json.dumps(job.config)
            status_val = job.status.value if hasattr(job.status, "value") else str(job.status)
            stage_val = job.stage.value if hasattr(job.stage, "value") else str(job.stage)

            with db_session(self._db_path) as conn:
                conn.execute("""
                    INSERT INTO jobs (
                        id, dataset_id, dataset_name, status, stage, progress_pct,
                        current_step, steps, config, created_at, started_at,
                        completed_at, duration_seconds, result_id, error, execution_logs
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        dataset_id = excluded.dataset_id,
                        dataset_name = excluded.dataset_name,
                        status = excluded.status,
                        stage = excluded.stage,
                        progress_pct = excluded.progress_pct,
                        current_step = excluded.current_step,
                        steps = excluded.steps,
                        config = excluded.config,
                        started_at = excluded.started_at,
                        completed_at = excluded.completed_at,
                        duration_seconds = excluded.duration_seconds,
                        result_id = excluded.result_id,
                        error = excluded.error,
                        execution_logs = excluded.execution_logs
                """, (
                    job.id, job.dataset_id, job.dataset_name, status_val, stage_val,
                    job.progress_pct, job.current_step, steps_json, config_json,
                    job.created_at, job.started_at, job.completed_at, job.duration_seconds,
                    job.result_id, job.error, logs_json
                ))
            return job

    def get_job(self, job_id: str) -> Optional[JobModel]:
        with self._lock:
            with db_session(self._db_path) as conn:
                row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
                if not row:
                    return None
                steps_data = json.loads(row["steps"])
                steps = [JobStep(**s) if isinstance(s, dict) else s for s in steps_data]
                return JobModel(
                    id=row["id"],
                    dataset_id=row["dataset_id"],
                    dataset_name=row["dataset_name"],
                    status=JobStatus(row["status"]),
                    stage=JobStage(row["stage"]),
                    progress_pct=row["progress_pct"],
                    current_step=row["current_step"],
                    steps=steps,
                    config=json.loads(row["config"]),
                    created_at=row["created_at"],
                    started_at=row["started_at"],
                    completed_at=row["completed_at"],
                    duration_seconds=row["duration_seconds"],
                    result_id=row["result_id"],
                    error=row["error"],
                    execution_logs=json.loads(row["execution_logs"]),
                )

    def list_jobs(self, dataset_id: Optional[str] = None) -> List[JobModel]:
        with self._lock:
            with db_session(self._db_path) as conn:
                if dataset_id:
                    rows = conn.execute(
                        "SELECT * FROM jobs WHERE dataset_id = ? ORDER BY created_at DESC", (dataset_id,)
                    ).fetchall()
                else:
                    rows = conn.execute("SELECT * FROM jobs ORDER BY created_at DESC").fetchall()

                jobs = []
                for row in rows:
                    steps_data = json.loads(row["steps"])
                    steps = [JobStep(**s) if isinstance(s, dict) else s for s in steps_data]
                    jobs.append(JobModel(
                        id=row["id"],
                        dataset_id=row["dataset_id"],
                        dataset_name=row["dataset_name"],
                        status=JobStatus(row["status"]),
                        stage=JobStage(row["stage"]),
                        progress_pct=row["progress_pct"],
                        current_step=row["current_step"],
                        steps=steps,
                        config=json.loads(row["config"]),
                        created_at=row["created_at"],
                        started_at=row["started_at"],
                        completed_at=row["completed_at"],
                        duration_seconds=row["duration_seconds"],
                        result_id=row["result_id"],
                        error=row["error"],
                        execution_logs=json.loads(row["execution_logs"]),
                    ))
                return jobs

    # ------------------ Results Operations ------------------
    @staticmethod
    def _build_lightweight_summary(results: Dict[str, Any]) -> Dict[str, Any]:
        """Extract lightweight result metadata and sync canonical priority/suspicious counts."""
        heavy_keys = {"ranked_queue", "signals", "oof_probs"}
        summary_doc = {k: v for k, v in results.items() if k not in heavy_keys}
        raw_queue = results.get("ranked_queue")
        existing_summary = dict(summary_doc.get("summary") or {})

        if isinstance(raw_queue, list) and len(raw_queue) > 0:
            classes_list = results.get("classes") or []
            high_count = 0
            med_count = 0
            low_count = 0
            for r in raw_queue:
                p_score = float(r.get("priority_score", 0.0))
                e_score = float(r.get("error_score", 0.0))
                act = r.get("actual_label")
                if act is None or act == "":
                    obs_raw = str(r.get("observed_label", ""))
                    if obs_raw.isdigit() and classes_list and int(obs_raw) < len(classes_list):
                        act = str(classes_list[int(obs_raw)])
                    else:
                        act = obs_raw
                else:
                    act = str(act)
                pred = str(r.get("predicted_label") or r.get("suggested_label") or act)
                is_mismatch = bool(act and pred and act != pred)
                if is_mismatch and (p_score >= 0.50 or e_score >= 0.50):
                    high_count += 1
                elif is_mismatch or p_score >= 0.35 or e_score >= 0.40:
                    med_count += 1
                else:
                    low_count += 1

            total_recs = len(raw_queue)
            suspicious_count = high_count + med_count
            existing_summary.update({
                "total_records": total_recs,
                "suspicious_labels": suspicious_count,
                "high_priority": high_count,
                "medium_priority": med_count,
                "low_priority": low_count,
            })
            summary_doc["summary"] = existing_summary
            summary_doc["priority_distribution"] = [
                {"label": "High", "count": high_count, "pct": round(high_count / max(1, total_recs) * 100, 1)},
                {"label": "Medium", "count": med_count, "pct": round(med_count / max(1, total_recs) * 100, 1)},
                {"label": "Low", "count": low_count, "pct": round(low_count / max(1, total_recs) * 100, 1)},
            ]
            summary_doc["total_candidates"] = total_recs
        elif "total_candidates" not in summary_doc:
            summary_doc["total_candidates"] = int(existing_summary.get("total_records", 0))
        return summary_doc

    def save_results(self, result_id: str, results: Dict[str, Any]):
        with self._lock:
            job_id = results.get("job_id", "")
            created_at = results.get("created_at", "")
            with db_session(self._db_path) as conn:
                conn.execute("""
                    INSERT INTO results (result_id, job_id, data_json, created_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(result_id) DO UPDATE SET
                        job_id = excluded.job_id,
                        data_json = excluded.data_json,
                        created_at = excluded.created_at
                """, (result_id, job_id, json.dumps(results), created_at))

            # Update bounded hot caches (avoid keeping stale entries)
            self._results_cache[result_id] = results
            self._results_cache.move_to_end(result_id)
            while len(self._results_cache) > 4:
                self._results_cache.popitem(last=False)

            self._results_summary_cache[result_id] = self._build_lightweight_summary(results)
            self._results_summary_cache.move_to_end(result_id)
            while len(self._results_summary_cache) > 32:
                self._results_summary_cache.popitem(last=False)

    def get_results(self, result_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            if result_id in self._results_cache:
                self._results_cache.move_to_end(result_id)
                return dict(self._results_cache[result_id])

            with db_session(self._db_path) as conn:
                row = conn.execute("SELECT data_json FROM results WHERE result_id = ?", (result_id,)).fetchone()
                if not row:
                    return None
                parsed = json.loads(row["data_json"])

            self._results_cache[result_id] = parsed
            self._results_cache.move_to_end(result_id)
            while len(self._results_cache) > 4:
                self._results_cache.popitem(last=False)

            if result_id not in self._results_summary_cache:
                self._results_summary_cache[result_id] = self._build_lightweight_summary(parsed)
                self._results_summary_cache.move_to_end(result_id)
                while len(self._results_summary_cache) > 32:
                    self._results_summary_cache.popitem(last=False)

            return dict(parsed)

    def get_results_summary(self, result_id: str) -> Optional[Dict[str, Any]]:
        """Return lightweight summary metadata without transferring multi-MB matrices."""
        with self._lock:
            if result_id in self._results_summary_cache:
                self._results_summary_cache.move_to_end(result_id)
                return dict(self._results_summary_cache[result_id])

            full = self.get_results(result_id)
            if not full:
                return None
            summary_doc = self._build_lightweight_summary(full)
            self._results_summary_cache[result_id] = summary_doc
            return dict(summary_doc)

    # ------------------ Corrections Operations ------------------
    def save_correction(self, job_id: str, correction: Dict[str, Any]):
        action_val = correction.get("action") or correction.get("status") or "relabel"
        reviewer_val = correction.get("reviewer") or correction.get("reviewer_id") or "human_reviewer"
        ts_val = correction.get("timestamp") or correction.get("corrected_at") or ""
        notes_val = correction.get("notes") if correction.get("notes") is not None else correction.get("reason")
        with self._lock:
            with db_session(self._db_path) as conn:
                # Accept both old names (action/reviewer/timestamp) and
                # new frontend-facing names (status/reviewer_id/corrected_at)
                action_val = (
                    correction.get("action")
                    or correction.get("status")
                    or "relabel"
                )
                reviewer_val = (
                    correction.get("reviewer")
                    or correction.get("reviewer_id")
                    or "human_reviewer"
                )
                timestamp_val = (
                    correction.get("timestamp")
                    or correction.get("corrected_at")
                    or ""
                )
                conn.execute("""
                    INSERT INTO corrections (
                        job_id, record_id, original_label, corrected_label,
                        action, reviewer, timestamp, notes, confidence, priority_score
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    job_id,
                    str(correction.get("record_id", "")),
                    str(correction.get("original_label", "")),
                    str(correction.get("corrected_label", "")),
                    str(action_val),
                    str(reviewer_val),
                    str(ts_val),
                    notes_val,
                    correction.get("confidence"),
                    correction.get("priority_score"),
                ))
            self._benchmark_cache.pop(job_id, None)

    def save_corrections_batch(self, job_id: str, corrections: List[Dict[str, Any]]):
        """Persist multiple corrections inside a single SQLite transaction."""
        if not corrections:
            return
        rows = []
        for c in corrections:
            action_val = c.get("action") or c.get("status") or "relabel"
            reviewer_val = c.get("reviewer") or c.get("reviewer_id") or "human_reviewer"
            ts_val = c.get("timestamp") or c.get("corrected_at") or ""
            notes_val = c.get("notes") if c.get("notes") is not None else c.get("reason")
            rows.append((
                job_id,
                str(c.get("record_id", "")),
                str(c.get("original_label", "")),
                str(c.get("corrected_label", "")),
                str(action_val),
                str(reviewer_val),
                str(ts_val),
                notes_val,
                c.get("confidence"),
                c.get("priority_score"),
            ))
        with self._lock:
            with db_session(self._db_path) as conn:
                conn.executemany("""
                    INSERT INTO corrections (
                        job_id, record_id, original_label, corrected_label,
                        action, reviewer, timestamp, notes, confidence, priority_score
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, rows)
            self._benchmark_cache.pop(job_id, None)

    def get_corrections(self, job_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            with db_session(self._db_path) as conn:
                rows = conn.execute(
                    "SELECT * FROM corrections WHERE job_id = ? ORDER BY timestamp ASC", (job_id,)
                ).fetchall()
                out = []
                for r in rows:
                    d = dict(r)
                    raw_action = str(d.get("action") or "relabel")
                    ui_status = "applied" if raw_action == "relabel" else raw_action
                    d.setdefault("status", ui_status)
                    d.setdefault("reviewer_id", d.get("reviewer") or "human")
                    d.setdefault("corrected_at", d.get("timestamp") or "")
                    d.setdefault("reason", d.get("notes") or "")
                    rec_id = str(d.get("record_id", ""))
                    if rec_id.startswith("rec-") and rec_id[4:].isdigit():
                        d.setdefault("sample_index", int(rec_id[4:]))
                    out.append(d)
                return out

    # ------------------ Versioning & Audit ------------------
    def get_version_manager(self, job_id: str) -> DatasetVersionManager:
        with self._lock:
            if job_id not in self._version_managers:
                self._version_managers[job_id] = DatasetVersionManager()
            return self._version_managers[job_id]

    def set_version_manager(self, job_id: str, vm: DatasetVersionManager):
        with self._lock:
            self._version_managers[job_id] = vm

    def get_audit_logger(self, job_id: str) -> AuditLogger:
        with self._lock:
            if job_id not in self._audit_loggers:
                self._audit_loggers[job_id] = AuditLogger()
            return self._audit_loggers[job_id]

    # ------------------ Binary Object Storage (T1.2) ------------------
    def save_job_arrays(self, job_id: str, X: Any, y: Any, label_encoder: Any = None):
        """Persist feature matrix and target vector as compressed binary .npz artifact."""
        with self._lock:
            job_art_dir = self._artifacts_dir / job_id
            job_art_dir.mkdir(parents=True, exist_ok=True)
            npz_path = job_art_dir / "arrays.npz"
            
            # Save compressed
            np.savez_compressed(npz_path, X=X, y=y)
            
            # Update hot cache
            self._job_arrays_cache[job_id] = {
                "X": X,
                "y": y,
                "label_encoder": label_encoder,
            }

    def get_job_arrays(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve feature matrix and target vector from memory cache or compressed disk artifact."""
        with self._lock:
            if job_id in self._job_arrays_cache:
                return self._job_arrays_cache[job_id]

            npz_path = self._artifacts_dir / job_id / "arrays.npz"
            if npz_path.exists():
                try:
                    data = np.load(npz_path, allow_pickle=True)
                    loaded = {
                        "X": data["X"],
                        "y": data["y"],
                        "label_encoder": None,
                    }
                    self._job_arrays_cache[job_id] = loaded
                    return loaded
                except Exception as e:
                    logger.warning(f"Failed to load arrays.npz for job {job_id}: {e}")
            return None

    def get_benchmark_cache(self, job_id: str, num_corrections: int) -> Optional[Dict[str, Any]]:
        with self._lock:
            cached = self._benchmark_cache.get(job_id)
            if cached and cached.get("corrections_count") == num_corrections:
                return cached.get("data")
            return None

    def set_benchmark_cache(self, job_id: str, num_corrections: int, data: Dict[str, Any]):
        with self._lock:
            self._benchmark_cache[job_id] = {
                "corrections_count": num_corrections,
                "data": data,
            }

    def get_benchmark_baseline(self, job_id: str) -> Optional[Dict[str, float]]:
        with self._lock:
            return self._benchmark_baseline_cache.get(job_id)

    def set_benchmark_baseline(self, job_id: str, metrics: Dict[str, float]):
        with self._lock:
            self._benchmark_baseline_cache[job_id] = dict(metrics)


# Global storage instance
storage = StorageManager()
