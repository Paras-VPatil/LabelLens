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

from backend.app.main import app
from backend.app.services.storage import storage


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
