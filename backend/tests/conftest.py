"""
Pytest fixtures and configuration for backend testing.
"""

import os
import tempfile
import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

# Ensure src and backend are in python path
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.config import settings
from backend.app.db.database import init_db
from backend.app.main import app
from backend.app.services.storage import storage


@pytest.fixture(scope="session", autouse=True)
def isolated_test_storage(tmp_path_factory):
    """Isolate backend tests from live backend_storage/labellens.db and data/uploads."""
    tmp_dir = tmp_path_factory.mktemp("labellens_test_db")
    test_db = tmp_dir / "test_labellens.db"
    test_artifacts = tmp_dir / "artifacts"
    test_uploads = tmp_dir / "uploads"
    test_artifacts.mkdir(parents=True, exist_ok=True)
    test_uploads.mkdir(parents=True, exist_ok=True)

    orig_db = storage._db_path
    orig_artifacts = storage._artifacts_dir
    orig_uploads = settings.UPLOAD_DIR

    storage._db_path = test_db
    storage._artifacts_dir = test_artifacts
    settings.UPLOAD_DIR = test_uploads
    storage._results_cache.clear()
    storage._results_summary_cache.clear()
    storage._benchmark_cache.clear()
    storage._benchmark_baseline_cache.clear()
    storage._job_arrays_cache.clear()
    init_db(test_db)
    storage._initialize_builtins()

    yield

    storage._db_path = orig_db
    storage._artifacts_dir = orig_artifacts
    settings.UPLOAD_DIR = orig_uploads


@pytest.fixture(scope="session")
def client():
    """FastAPI TestClient fixture."""
    with TestClient(app) as c:
        yield c


@pytest.fixture
def sample_csv_bytes():
    """Generates a small valid binary classification CSV in bytes."""
    csv_content = (
        "feature1,feature2,feature3,target\n"
        "1.2,3.4,0.5,0\n"
        "2.3,1.1,0.8,0\n"
        "0.9,4.2,1.5,0\n"
        "1.5,2.8,0.2,0\n"
        "3.1,0.5,2.1,0\n"
        "7.8,8.9,6.5,1\n"
        "8.2,9.1,7.0,1\n"
        "9.0,7.5,8.2,1\n"
        "6.9,8.4,7.8,1\n"
        "8.5,9.6,8.0,1\n"
        "1.1,3.0,0.4,0\n"
        "7.4,8.1,6.8,1\n"
    )
    return csv_content.encode("utf-8")
