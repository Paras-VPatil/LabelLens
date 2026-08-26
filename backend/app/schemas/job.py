"""
Pydantic Schemas for Job Orchestration and Status Tracking.
"""

from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field


class JobCreateRequest(BaseModel):
    """Payload to launch a processing job."""

    dataset_id: str
    target_column: Optional[str] = None
    config: Optional[Dict[str, Any]] = Field(default_factory=dict)


class JobCreateResponse(BaseModel):
    """Response returned upon initiating a processing job."""

    job_id: str
    id: Optional[str] = None
    status: str = "queued"


class JobStatusResponse(BaseModel):
    """Real-time job execution status response."""

    job_id: str
    status: str
    stage: str
    progress: int  # 0 to 100
    current_step: Optional[str] = None
    error: Optional[str] = None


class JobStepSchema(BaseModel):
    """Pipeline execution step summary."""

    id: int
    name: str
    status: str  # pending, running, completed, failed
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    duration_seconds: Optional[float] = None


class JobDetailResponse(BaseModel):
    """Comprehensive job detail schema."""

    id: str
    job_id: Optional[str] = None
    dataset_id: str
    dataset_name: str
    status: str
    stage: str
    progress_pct: int
    current_step: Optional[str] = None
    steps: List[JobStepSchema] = Field(default_factory=list)
    created_at: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    duration_seconds: Optional[float] = None
    result_id: Optional[str] = None
    error: Optional[str] = None
    config: Dict[str, Any] = Field(default_factory=dict)
    execution_logs: List[str] = Field(default_factory=list)

    model_config = {
        "protected_namespaces": (),
    }


class JobListResponse(BaseModel):
    """List of jobs response schema."""

    total: int
    jobs: List[JobDetailResponse]
