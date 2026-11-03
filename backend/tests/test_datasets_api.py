"""
Unit & Integration tests for Dataset Ingestion API Endpoints.
Tests:
  - POST /datasets (Multipart CSV upload)
  - GET  /datasets (List)
  - GET  /datasets/{id} (Metadata inspect)
  - POST /datasets/{id}/validate (Data profiling validation)
  - DELETE /datasets/{id} (Deletion)
  - /api/datasets alias routing
"""

import io
import pytest


def test_root_health(client):
    """Test health check and root endpoints."""
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "online"

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"


def test_list_builtin_datasets(client):
    """Test that built-in datasets are registered and listed."""
    response = client.get("/datasets")
    assert response.status_code == 200
    data = response.json()
    assert data["total"] >= 3
    ids = [d["id"] for d in data["datasets"]]
    assert "ds-breast-cancer" in ids
    assert "ds-wine" in ids
    assert "ds-adult" in ids


def test_upload_dataset_multipart(client, sample_csv_bytes):
    """Test uploading a new dataset via POST /datasets."""
    files = {"file": ("synthetic_test.csv", sample_csv_bytes, "text/csv")}
    data = {
        "target_column": "target",
        "task_type": "binary",
        "dataset_name": "Synthetic Test Data",
    }

    response = client.post("/datasets", files=files, data=data)
    assert response.status_code == 201
    payload = response.json()

    # Validate dataset entity structure
    assert "id" in payload
    assert payload["filename"] == "synthetic_test.csv"
    assert payload["file_type"] == "csv"
    assert payload["target_column"] == "target"
    assert payload["task_type"] == "binary"
    assert payload["status"] == "ready"
    assert payload["num_rows"] == 12
    assert payload["num_features"] == 3
    assert set(payload["classes"]) == {"0", "1"}


def test_get_dataset_detail(client):
    """Test fetching specific dataset details."""
    response = client.get("/datasets/ds-breast-cancer")
    assert response.status_code == 200
    data = response.json()
    assert data["id"] == "ds-breast-cancer"
    assert data["num_rows"] == 569
    assert data["num_features"] == 30
    assert data["task_type"] == "binary"


def test_validate_dataset(client):
    """Test dataset validation endpoint."""
    response = client.post("/datasets/ds-breast-cancer/validate")
    assert response.status_code == 200
    data = response.json()
    assert data["is_valid"] is True
    assert data["num_samples"] == 569
    assert data["num_features"] == 30
    assert data["num_classes"] == 2


def test_api_prefix_compatibility(client):
    """Verify that /api/datasets also functions identical to /datasets for frontend."""
    res1 = client.get("/datasets")
    res2 = client.get("/api/datasets")
    assert res1.status_code == 200
    assert res2.status_code == 200
    assert res1.json()["total"] == res2.json()["total"]


def test_delete_dataset(client, sample_csv_bytes):
    """Test deleting an uploaded dataset."""
    files = {"file": ("temp_delete.csv", sample_csv_bytes, "text/csv")}
    upload_res = client.post("/datasets", files=files)
    assert upload_res.status_code == 201
    ds_id = upload_res.json()["id"]

    # Delete
    del_res = client.delete(f"/datasets/{ds_id}")
    assert del_res.status_code == 200

    # Ensure 404 after deletion
    get_res = client.get(f"/datasets/{ds_id}")
    assert get_res.status_code == 404

def test_profile_target_column_endpoint(client, sample_csv_bytes):
    """Test dynamically profiling target columns on a dataset."""
    # Test on builtin dataset ds-breast-cancer
    res = client.get("/api/datasets/ds-breast-cancer/profile-target?target_column=target")
    assert res.status_code == 200
    profile = res.json()
    assert profile["target_column"] == "target"
    assert profile["task_type"] == "binary"
    assert profile["n_unique"] == 2
    assert set(profile["classes"]) == {"0", "1"}
    assert "class_distribution" in profile
    assert profile["class_distribution"]["0"] + profile["class_distribution"]["1"] == 569

    # Test invalid column returns 400
    res_err = client.get("/api/datasets/ds-breast-cancer/profile-target?target_column=non_existent_col")
    assert res_err.status_code == 400
    assert "not found" in res_err.json()["detail"].lower()

    # Test uploading dataset includes precomputed column_distributions
    files = {"file": ("profile_test.csv", sample_csv_bytes, "text/csv")}
    upload_res = client.post("/api/datasets", files=files)
    assert upload_res.status_code == 201
    data = upload_res.json()
    assert "column_distributions" in data
    assert "target" in data["column_distributions"]
    assert data["column_distributions"]["target"] == {"0": 6, "1": 6}

    # Clean up
    client.delete(f"/api/datasets/{data['id']}")

