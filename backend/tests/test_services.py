"""
Unit tests for Backend Service Wrappers (DatasetService & JobService).
Verifies that existing ML algorithms are called correctly without duplication.
"""

import pytest
import pandas as pd
from backend.app.services.dataset_service import dataset_service
from backend.app.services.job_service import job_service


def test_dataset_service_builtin():
    """Verify dataset service loads built-in datasets properly."""
    dataset = dataset_service.get_dataset("ds-breast-cancer")
    assert dataset is not None
    assert dataset.num_rows == 569
    assert dataset.num_features == 30

    df = dataset_service.load_dataframe(dataset)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 569


def test_dataset_service_validation():
    """Verify dataset service validation audit logic."""
    report = dataset_service.validate_dataset("ds-breast-cancer")
    assert report["is_valid"] is True
    assert report["num_samples"] == 569
    assert report["num_classes"] == 2
    assert len(report["issues"]) == 0


def test_job_service_lifecycle():
    """Verify job service initializes and executes through pipeline stages."""
    job = job_service.create_job(
        dataset_id="ds-wine",
        config={"n_folds": 2, "random_state": 42},
        run_in_background=False,
    )
    assert job.status == "completed"
    assert job.stage == "completed"
    assert job.progress_pct == 100
    assert len(job.steps) == 6
    for step in job.steps:
        assert step.status == "completed"
