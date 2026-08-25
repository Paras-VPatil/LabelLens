"""
Job Orchestration and Status Tracking API Endpoints.
Conforms to TASK 1 Contract:
  POST /jobs -> Create processing job (Returns {"job_id": "...", "status": "queued"})
  GET  /jobs/{job_id}/status -> Real-time status inspection
  GET  /jobs/{job_id} -> Full job detail and logs
  GET  /jobs -> List all jobs
  POST /jobs/{job_id}/cancel -> Cancel job
  POST /jobs/{job_id}/retry -> Retry job
  GET  /jobs/{job_id}/results -> Get final packaged results
"""

from typing import Optional
from fastapi import APIRouter, HTTPException, Query, status
from backend.app.schemas.job import (
    JobCreateRequest,
    JobCreateResponse,
    JobStatusResponse,
    JobDetailResponse,
    JobListResponse,
)
from backend.app.services.job_service import job_service
from backend.app.services.storage import storage

router = APIRouter(prefix="/jobs", tags=["Jobs"])


@router.post(
    "",
    response_model=JobCreateResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create Processing Job",
    description="Enqueue a background LabelLens error detection and prioritization job for a dataset.",
)
async def create_job(payload: JobCreateRequest):
    """Launch asynchronous processing job."""
    try:
        job = job_service.create_job(
            dataset_id=payload.dataset_id,
            target_column=payload.target_column,
            config=payload.config,
            run_in_background=True,
        )
        return {"job_id": job.id, "status": job.status}
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create job: {str(e)}",
        )


@router.get(
    "/{job_id}/status",
    response_model=JobStatusResponse,
    summary="Check Job Status",
    description="Inspect the real-time execution status, stage, and completion progress percentage of a job.",
)
async def get_job_status(job_id: str):
    """Get live job status and progress."""
    status_info = job_service.get_job_status(job_id)
    if not status_info:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job with ID '{job_id}' not found.",
        )
    return status_info


@router.get(
    "/{job_id}",
    response_model=JobDetailResponse,
    summary="Get Job Details",
    description="Retrieve comprehensive details, step-by-step timestamps, and execution logs for a job.",
)
async def get_job(job_id: str):
    """Get complete job details."""
    job = job_service.get_job(job_id)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job with ID '{job_id}' not found.",
        )
    job_dict = job.model_dump()
    job_dict["job_id"] = job.id
    return job_dict


@router.get(
    "",
    response_model=JobListResponse,
    summary="List Jobs",
    description="Retrieve list of all processing jobs, optionally filtered by dataset ID.",
)
async def list_jobs(dataset_id: Optional[str] = Query(None, description="Filter jobs by dataset ID")):
    """List all processing jobs."""
    jobs = job_service.list_jobs(dataset_id=dataset_id)
    job_dicts = []
    for j in jobs:
        d = j.model_dump()
        d["job_id"] = j.id
        job_dicts.append(d)
    return {"total": len(jobs), "jobs": job_dicts}


@router.post(
    "/{job_id}/cancel",
    summary="Cancel Job",
    description="Cancel an active or queued processing job.",
)
async def cancel_job(job_id: str):
    """Cancel job by ID."""
    success = job_service.cancel_job(job_id)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Cannot cancel job '{job_id}' (not found or already finished).",
        )
    return {"status": "cancelled", "job_id": job_id}


@router.post(
    "/{job_id}/retry",
    response_model=JobCreateResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Retry Failed/Cancelled Job",
    description="Re-queue a job with the same dataset and configuration.",
)
async def retry_job(job_id: str):
    """Retry a job."""
    try:
        new_job = job_service.retry_job(job_id)
        return {"job_id": new_job.id, "status": new_job.status}
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e),
        )


@router.get(
    "/{job_id}/results",
    summary="Get Job Execution Results",
    description="Retrieve the output results (signals, ranked review queue, metrics) of a completed job.",
)
async def get_job_results(job_id: str):
    """Fetch completed job results."""
    job = job_service.get_job(job_id)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job with ID '{job_id}' not found.",
        )
    if job.status != "completed":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Results are not available. Job is currently in status '{job.status}'.",
        )
    results = storage.get_results(job.result_id)
    if not results:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Result data for job '{job_id}' not found.",
        )
    return results
