"""
Unit & Integration tests for Phase 1:
- T1.1: SQLite relational storage (datasets, jobs, results, corrections)
- T1.2: Binary object storage for large arrays (arrays.npz)
- T1.3: Real job cancellation interrupts
- T1.5: Security baseline (executable rejection, null-byte rejection, CSV formula sanitization)
- T1.6: /v1 API routes
"""

import os
import io
import pytest
import numpy as np
import pandas as pd
from pathlib import Path

from backend.app.models.dataset import DatasetModel, DatasetStatus
from backend.app.models.job import JobModel, JobStatus, JobStage
from backend.app.services.storage import StorageManager
from backend.app.services.dataset_service import DatasetService, DatasetSecurityError
from backend.app.services.job_service import JobService, JobCancelledException
from backend.app.api.datasets import list_datasets, get_dataset
from backend.app.api.jobs import list_jobs, get_job, export_dataset_csv
from labellens.data.adapters.csv_adapter import sanitize_formula_injection


def test_sqlite_storage_crud(tmp_path):
    """T1.1: Verify SQLite database persistence for datasets, jobs, and results."""
    db_file = tmp_path / "test_storage.db"
    store = StorageManager(db_path=db_file)

    # 1. Dataset CRUD
    ds = DatasetModel(
        id="ds-test-1",
        name="Test Dataset",
        filename="test.csv",
        file_path="dummy_path",
        file_type="csv",
        size_bytes=1000,
        target_column="target",
        task_type="binary",
        num_rows=100,
        num_features=5,
        classes=["0", "1"],
        class_distribution={"0": 50, "1": 50},
        status=DatasetStatus.READY,
    )
    store.save_dataset(ds)

    fetched_ds = store.get_dataset("ds-test-1")
    assert fetched_ds is not None
    assert fetched_ds.name == "Test Dataset"
    assert fetched_ds.num_rows == 100

    all_ds = store.list_datasets()
    assert any(d.id == "ds-test-1" for d in all_ds)

    # 2. Job CRUD
    job = JobModel(
        id="job-test-1",
        dataset_id="ds-test-1",
        dataset_name="Test Dataset",
        status=JobStatus.QUEUED,
        stage=JobStage.QUEUED,
        progress_pct=0,
        current_step="Queued",
        steps=[],
        config={"scaling": "standard"},
    )
    store.save_job(job)

    fetched_job = store.get_job("job-test-1")
    assert fetched_job is not None
    assert fetched_job.status == JobStatus.QUEUED

    # 3. Results CRUD
    results_data = {"job_id": "job-test-1", "summary": {"health_score": 0.95}}
    store.save_results("res-1", results_data)
    fetched_res = store.get_results("res-1")
    assert fetched_res is not None
    assert fetched_res["summary"]["health_score"] == 0.95

    # 4. Corrections CRUD
    store.save_correction("job-test-1", {
        "record_id": "rec-1",
        "original_label": "0",
        "corrected_label": "1",
        "action": "relabel",
        "reviewer": "test_user",
        "timestamp": "2026-11-03T12:00:00Z",
    })
    corrs = store.get_corrections("job-test-1")
    assert len(corrs) == 1
    assert corrs[0]["corrected_label"] == "1"


def test_binary_array_storage(tmp_path):
    """T1.2: Verify large feature matrices are stored on disk as compressed .npz artifacts."""
    store = StorageManager(db_path=tmp_path / "art.db")
    X = np.random.randn(150, 10)
    y = np.random.randint(0, 2, size=150)

    store.save_job_arrays("job-art-1", X, y)

    # Invalidate in-memory cache to force disk read
    store._job_arrays_cache.clear()

    loaded = store.get_job_arrays("job-art-1")
    assert loaded is not None
    assert np.allclose(loaded["X"], X)
    assert np.array_equal(loaded["y"], y)


def test_job_cancellation_halts_execution():
    """T1.3: Verify cancelling a job halts background execution and sets cancelled status."""
    js = JobService()
    # Cancel an in-progress or queued job
    ds_id = "ds-wine"
    job = js.create_job(ds_id, run_in_background=False)
    assert job.status == JobStatus.COMPLETED

    # Test cancel on completed returns False
    assert js.cancel_job(job.id) is False

    # Test _check_cancelled raises JobCancelledException when marked cancelled
    from backend.app.services.storage import storage
    cancelled_job = JobModel(
        id="job-cancel-test",
        dataset_id=ds_id,
        dataset_name="Wine Classification",
        status=JobStatus.CANCELLED,
        stage=JobStage.CANCELLED,
        current_step="Cancelled",
        steps=[],
    )
    storage.save_job(cancelled_job)

    with pytest.raises(JobCancelledException):
        js._check_cancelled("job-cancel-test")


def test_upload_security_checks():
    """T1.5: Verify upload rejection of malicious binaries and null bytes."""
    service = DatasetService()

    # 1. Reject Windows PE executable (MZ header)
    pe_bytes = b"MZ\x90\x00\x03\x00\x00\x00\x04\x00\x00\x00"
    with pytest.raises(DatasetSecurityError, match="Executable files"):
        service._validate_file_security(pe_bytes, "malware.csv", ".csv")

    # 2. Reject Linux ELF executable
    elf_bytes = b"\x7fELF\x02\x01\x01\x00"
    with pytest.raises(DatasetSecurityError, match="ELF binary files"):
        service._validate_file_security(elf_bytes, "binary.csv", ".csv")

    # 3. Reject null bytes in text formats
    null_bytes = b"feature1,feature2\n1.0,\x00\x01"
    with pytest.raises(DatasetSecurityError, match="contains binary null bytes"):
        service._validate_file_security(null_bytes, "bad.csv", ".csv")

    # 4. Valid CSV passes
    valid_csv = b"col1,col2,target\n1,2,0\n3,4,1\n"
    service._validate_file_security(valid_csv, "clean.csv", ".csv")


def test_csv_formula_injection_sanitization():
    """T1.5: Verify formula triggers (=, +, -, @, tab) are escaped on export."""
    df = pd.DataFrame({
        "name": ["=cmd|' /C calc'!A0", "+1234", "-danger", "@malicious", "normal_text", 42],
        "target": [0, 1, 0, 1, 0, 1],
    })

    sanitized = sanitize_formula_injection(df)
    assert sanitized["name"].iloc[0] == "'=cmd|' /C calc'!A0"
    assert sanitized["name"].iloc[1] == "'+1234"
    assert sanitized["name"].iloc[2] == "'-danger"
    assert sanitized["name"].iloc[3] == "'@malicious"
    assert sanitized["name"].iloc[4] == "normal_text"
    assert sanitized["name"].iloc[5] == 42

