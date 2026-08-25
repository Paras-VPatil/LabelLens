"""
Backend Configuration for LabelLens FastAPI Server.
"""

import os
from pathlib import Path
from typing import List
from pydantic import BaseModel, Field


class Settings(BaseModel):
    """Application configuration settings."""

    API_TITLE: str = "LabelLens Backend API"
    API_VERSION: str = "0.1.0"
    API_DESCRIPTION: str = (
        "Dataset Ingestion & Job Orchestration API for Adaptive Label-Error Detection"
    )

    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))
    DEBUG: bool = os.getenv("DEBUG", "false").lower() == "true"

    # CORS origins for frontend integration
    CORS_ORIGINS: List[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "*"
    ]

    # File paths
    BASE_DIR: Path = Path(__file__).resolve().parents[2]
    DATA_DIR: Path = BASE_DIR / "data"
    UPLOAD_DIR: Path = DATA_DIR / "uploads"
    ARTIFACTS_DIR: Path = BASE_DIR / "artifacts"
    STORAGE_DIR: Path = BASE_DIR / "backend_storage"

    # Default limits
    MAX_UPLOAD_SIZE_BYTES: int = 100 * 1024 * 1024  # 100MB

    model_config = {
        "protected_namespaces": (),
        "arbitrary_types_allowed": True
    }


settings = Settings()

# Ensure required directories exist
settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
settings.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
settings.STORAGE_DIR.mkdir(parents=True, exist_ok=True)
