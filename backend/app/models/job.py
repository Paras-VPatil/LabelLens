"""
Job Domain Model for asynchronous pipeline execution.
"""

from enum import Enum
from typing import Optional, List, Dict, Any
from datetime import datetime, timezone
from pydantic import BaseModel, Field


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobStage(str, Enum):
    QUEUED = "queued"
    DATASET_VALIDATION = "dataset_validation"
    PREPARING_DATA = "preparing_data"
    BASELINE_MODEL = "baseline_model"
    COMPUTING_SIGNALS = "computing_signals"
    CALCULATING_PRIORITY = "calculating_priority_scores"
    PREPARING_RESULTS = "preparing_results"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobStep(BaseModel):
    """Execution step within a pipeline job."""

    id: int
    name: str
    status: str = "pending"  # pending, running, completed, failed
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    duration_seconds: Optional[float] = None


class JobModel(BaseModel):
    """Internal job entity representation."""

    id: str  # e.g. job-abc123
    dataset_id: str
    dataset_name: str
    status: JobStatus = JobStatus.QUEUED
    stage: JobStage = JobStage.QUEUED
    progress_pct: int = 0
    current_step: Optional[str] = None
    steps: List[JobStep] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    duration_seconds: Optional[float] = None
    result_id: Optional[str] = None
    error: Optional[str] = None
    config: Dict[str, Any] = Field(default_factory=dict)
    execution_logs: List[str] = Field(default_factory=list)

    model_config = {
        "protected_namespaces": (),
        "use_enum_values": True,
    }
