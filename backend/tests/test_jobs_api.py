"""
Unit & Integration tests for Job Orchestration & Status Tracking API Endpoints.
Tests:
  - POST /jobs (Create processing job)
  - GET  /jobs/{id}/status (Check job status, stage, progress)
  - GET  /jobs/{id} (Full job details)
  - GET  /jobs (List all jobs)
  - POST /jobs/{id}/cancel (Job cancellation)
  - GET  /jobs/{id}/results (Completed pipeline results)
"""

import time
import pytest
from backend.app.services.job_service import job_service


def test_create_job_contract(client):
    """Test POST /jobs returns {"job_id": "...", "status": "queued"}."""
    payload = {
        "dataset_id": "ds-breast-cancer",
        "config": {"n_folds": 2, "random_state": 42},
    }
    response = client.post("/jobs", json=payload)
    assert response.status_code == 201
    data = response.json()
    assert "job_id" in data
    assert data["status"] in ["queued", "running"]


def test_get_job_status(client):
    """Test GET /jobs/{job_id}/status schema and progress values."""
    payload = {"dataset_id": "ds-breast-cancer"}
    create_res = client.post("/jobs", json=payload)
    job_id = create_res.json()["job_id"]

    status_res = client.get(f"/jobs/{job_id}/status")
    assert status_res.status_code == 200
    status_data = status_res.json()

    assert status_data["job_id"] == job_id
    assert "status" in status_data
    assert "stage" in status_data
    assert "progress" in status_data
    assert isinstance(status_data["progress"], int)


def test_end_to_end_job_execution(client):
    """Test complete pipeline execution and result retrieval."""
    # Execute job synchronously to test result storage
    job = job_service.create_job(
        dataset_id="ds-breast-cancer",
        config={"n_folds": 2, "random_state": 42},
        run_in_background=False,
    )
    assert job.status == "completed"
    assert job.progress_pct == 100
    assert job.result_id is not None

    # Verify status API returns completed
    status_res = client.get(f"/jobs/{job.id}/status")
    assert status_res.status_code == 200
    assert status_res.json()["status"] == "completed"
    assert status_res.json()["progress"] == 100

    # Verify results endpoint
    results_res = client.get(f"/jobs/{job.id}/results")
    assert results_res.status_code == 200
    results_data = results_res.json()
    assert results_data["job_id"] == job.id
    assert "signals" in results_data
    assert "ranked_queue" in results_data
    assert len(results_data["ranked_queue"]) > 0


def test_cancel_job(client):
    """Test cancelling an enqueued job."""
    payload = {"dataset_id": "ds-breast-cancer"}
    create_res = client.post("/jobs", json=payload)
    job_id = create_res.json()["job_id"]

    cancel_res = client.post(f"/jobs/{job_id}/cancel")
    assert cancel_res.status_code == 200
    assert cancel_res.json()["status"] == "cancelled"


def test_list_jobs(client):
    """Test GET /jobs."""
    response = client.get("/jobs")
    assert response.status_code == 200
    data = response.json()
    assert "total" in data
    assert "jobs" in data
    assert data["total"] >= 1
