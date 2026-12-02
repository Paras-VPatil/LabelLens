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
import uuid
from datetime import datetime, timezone
from typing import Annotated, Optional, List, Dict, Any
import numpy as np
import pandas as pd
from fastapi import APIRouter, Body, HTTPException, Query, status, Response
from backend.app.schemas.job import (
    JobCreateRequest,
    JobCreateResponse,
    JobStatusResponse,
    JobDetailResponse,
    JobListResponse,
    CorrectionApplyRequest,
    CorrectionResponse,
)
from backend.app.services.job_service import job_service
from backend.app.services.dataset_service import dataset_service
from backend.app.services.storage import storage
from labellens.evaluation.retrainer import DownstreamRetrainer

router = APIRouter(prefix="/jobs", tags=["Jobs"])


# NOTE: static routes MUST be declared before /{job_id} wildcard routes
@router.get("/corrections-summary", summary="Correction counts for all jobs")
def corrections_summary():
    """Return {job_id, count} for every job that has at least one correction.
    Must be declared BEFORE /{job_id} routes to avoid being swallowed by the wildcard."""
    all_jobs = job_service.list_jobs()
    job_list = all_jobs if isinstance(all_jobs, list) else (all_jobs.get("jobs") or [])
    result = []
    for j in job_list:
        jid = j.get("id") if isinstance(j, dict) else getattr(j, "id", None)
        if not jid:
            continue
        corrs = storage.get_corrections(jid)
        if corrs:
            result.append({"job_id": jid, "count": len(corrs)})
    return {"summary": result}


@router.post(
    "",
    response_model=JobCreateResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create Processing Job",
    description="Enqueue a background LabelLens error detection and prioritization job for a dataset.",
)
def create_job(payload: JobCreateRequest):
    """Launch asynchronous processing job."""
    try:
        job = job_service.create_job(
            dataset_id=payload.dataset_id,
            target_column=payload.target_column,
            config=payload.config,
            run_in_background=True,
        )
        return {"job_id": job.id, "id": job.id, "status": job.status}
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
def get_job_status(job_id: str):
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
def get_job(job_id: str):
    """Get complete job details."""
    job = job_service.get_job(job_id)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job with ID '{job_id}' not found.",
        )
    return job


@router.get(
    "",
    response_model=JobListResponse,
    summary="List Jobs",
    description="Query all processing jobs across datasets, ordered chronologically with optional dataset filtering.",
)
def list_jobs(dataset_id: Optional[str] = Query(None)):
    """List execution jobs with optional dataset filter."""
    jobs = job_service.list_jobs(dataset_id=dataset_id)
    return {"total": len(jobs), "jobs": jobs}


@router.post(
    "/{job_id}/cancel",
    summary="Cancel Job",
    description="Terminate an ongoing or queued processing job.",
)
def cancel_job(job_id: str):
    """Cancel processing execution."""
    success = job_service.cancel_job(job_id)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Job '{job_id}' is not in a cancellable state or does not exist.",
        )
    return {"message": f"Job '{job_id}' cancelled successfully.", "status": "cancelled"}


@router.post(
    "/{job_id}/retry",
    response_model=JobCreateResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Retry Job",
    description="Re-queue a failed or terminated job with the identical dataset and configuration parameters.",
)
def retry_job(job_id: str):
    """Retry failed processing execution."""
    try:
        new_job = job_service.retry_job(job_id)
        return {"job_id": new_job.id, "id": new_job.id, "status": new_job.status}
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e),
        )


@router.get(
    "/{job_id}/results",
    summary="Get Job Results",
    description="Retrieve packaged ML analysis results, including ranked candidates, health score, and signal scores.",
)
def get_job_results(
    job_id: str,
    summary_only: Annotated[bool, Query(description="Return lightweight summary & chart distributions without full queue/matrices.")] = False,
    queue_limit: Annotated[Optional[int], Query(ge=0, description="Optional cap on returned ranked_queue items.")] = None,
):
    """Retrieve packaged job results."""
    job = job_service.get_job(job_id)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job with ID '{job_id}' not found.",
        )

    if job.status != "completed":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Job '{job_id}' is currently in '{job.status}' status. Results are only accessible once completed.",
        )

    if not job.result_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Results pointer missing for job '{job_id}'.",
        )

    results = storage.get_results_summary(job.result_id) if summary_only else storage.get_results(job.result_id)
    if not results:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Result data for job '{job_id}' not found.",
        )

    corrections = storage.get_corrections(job_id)
    applied_count = sum(1 for c in corrections if c.get("status") in ("applied", "relabel") or c.get("action") in ("applied", "relabel"))

    existing_summary = dict(results.get("summary") or {})
    default_signal_defs = results.get("signal_definitions") or [
        {"id": "signal_a", "name": "Model Uncertainty (Signal A)", "weight": 0.25, "description": "Out-of-fold entropy, margin confidence, and predicted-vs-observed probability discrepancy."},
        {"id": "signal_b", "name": "Neighborhood Disagreement (Signal B)", "weight": 0.25, "description": "k-NN feature-space label disagreement with local neighbors."},
        {"id": "signal_c", "name": "Ensemble Disagreement (Signal C)", "weight": 0.25, "description": "Variance across out-of-fold predictions of diverse baseline models."},
        {"id": "signal_d", "name": "Feature Outlierness (Signal D)", "weight": 0.25, "description": "Isolation Forest and Local Outlier Factor anomaly scoring in feature space."},
    ]

    if summary_only:
        total_recs = int(existing_summary.get("total_records") or results.get("total_candidates") or 0)
        high_count = int(existing_summary.get("high_priority", 0))
        med_count = int(existing_summary.get("medium_priority", 0))
        low_count = int(existing_summary.get("low_priority", max(0, total_recs - high_count - med_count)))
        suspicious_count = int(existing_summary.get("suspicious_labels", high_count + med_count))
        health_score = existing_summary.get(
            "health_score",
            round(max(0.0, 1.0 - (suspicious_count / max(1, total_recs))), 3),
        )
        pending_count = max(0, suspicious_count - applied_count)

        return {
            **results,
            "summary": {
                **existing_summary,
                "total_records": total_recs,
                "suspicious_labels": suspicious_count,
                "high_priority": high_count,
                "medium_priority": med_count,
                "low_priority": low_count,
                "health_score": health_score,
                "review_pending": pending_count,
                "corrections_applied": applied_count,
            },
            "priority_distribution": results.get("priority_distribution") or [
                {"label": "High", "count": high_count, "pct": round(high_count / max(1, total_recs) * 100, 1)},
                {"label": "Medium", "count": med_count, "pct": round(med_count / max(1, total_recs) * 100, 1)},
                {"label": "Low", "count": low_count, "pct": round(low_count / max(1, total_recs) * 100, 1)},
            ],
            "signal_definitions": default_signal_defs,
            "total_candidates": results.get("total_candidates", total_recs),
            "summary_only": True,
        }

    # Full payload mode: build queue records (or capped subset if queue_limit provided)
    records = _build_queue_records(job_id, results, limit=queue_limit)
    total_recs = int(results.get("total_candidates") or len(results.get("ranked_queue", [])) or len(records))
    if queue_limit is None:
        high_count = sum(1 for r in records if r.get("priority") == "high")
        med_count = sum(1 for r in records if r.get("priority") == "medium")
        low_count = sum(1 for r in records if r.get("priority") == "low")
    else:
        high_count = int(existing_summary.get("high_priority", 0))
        med_count = int(existing_summary.get("medium_priority", 0))
        low_count = int(existing_summary.get("low_priority", max(0, total_recs - high_count - med_count)))
    suspicious_count = high_count + med_count
    health_score = existing_summary.get(
        "health_score",
        round(max(0.0, 1.0 - (suspicious_count / max(1, total_recs))), 3),
    )
    pending_count = max(0, suspicious_count - applied_count)

    return {
        **results,
        "summary": {
            **existing_summary,
            "total_records": total_recs,
            "suspicious_labels": suspicious_count,
            "high_priority": high_count,
            "medium_priority": med_count,
            "low_priority": low_count,
            "health_score": health_score,
            "review_pending": pending_count,
            "corrections_applied": applied_count,
        },
        "priority_distribution": [
            {"label": "High", "count": high_count, "pct": round(high_count / max(1, total_recs) * 100, 1)},
            {"label": "Medium", "count": med_count, "pct": round(med_count / max(1, total_recs) * 100, 1)},
            {"label": "Low", "count": low_count, "pct": round(low_count / max(1, total_recs) * 100, 1)},
        ],
        "signal_definitions": default_signal_defs,
        "ranked_queue": records,
        "total_candidates": total_recs,
    }


def _resolve_raw_record_meta(r: dict, classes_list: list, oof_probs: Any = None) -> tuple:
    """Fast scalar extraction for filtering/counting without constructing full record dicts."""
    s_idx = int(r.get("sample_index", 0))
    rec_id = f"rec-{s_idx}"
    p_score = float(r.get("priority_score", 0.0))
    e_score = float(r.get("error_score", 0.0))

    obs_raw = str(r.get("observed_label", ""))
    actual_label = r.get("actual_label")
    if actual_label is None or actual_label == "":
        if obs_raw.isdigit() and classes_list and int(obs_raw) < len(classes_list):
            actual_label = str(classes_list[int(obs_raw)])
        else:
            actual_label = obs_raw
    else:
        actual_label = str(actual_label)

    pred_label = r.get("predicted_label")
    if pred_label is None or pred_label == "":
        if oof_probs is not None and s_idx < len(oof_probs):
            row_p = oof_probs[s_idx]
            pred_idx = int(max(range(len(row_p)), key=lambda i: row_p[i])) if len(row_p) > 0 else 0
            pred_label = str(classes_list[pred_idx]) if pred_idx < len(classes_list) else str(pred_idx)
        elif r.get("suggested_label"):
            pred_label = str(r.get("suggested_label"))
        else:
            pred_label = actual_label
    else:
        pred_label = str(pred_label)

    is_mismatch = bool(actual_label and pred_label and actual_label != pred_label)
    if is_mismatch and (p_score >= 0.50 or e_score >= 0.50):
        priority_level = "high"
    elif is_mismatch or p_score >= 0.35 or e_score >= 0.40:
        priority_level = "medium"
    else:
        priority_level = "low"

    return s_idx, rec_id, actual_label, pred_label, p_score, e_score, priority_level


def _format_queue_record(
    r: dict,
    status_val: str,
    classes_list: list,
    oof_probs: Any = None,
    df_raw: Optional[pd.DataFrame] = None,
    target_col: Optional[str] = None,
    include_row_data: bool = True,
) -> dict:
    """Format a single raw queue entry into the API/UI record schema."""
    s_idx, rec_id, actual_label, pred_label, p_score, e_score, priority_level = _resolve_raw_record_meta(
        r, classes_list, oof_probs
    )
    sig_a = float(r.get("signal_a", 0.0))
    sig_b = float(r.get("signal_b", 0.0))
    sig_c = float(r.get("signal_c", 0.0))
    sig_d = float(r.get("signal_d", 0.0))
    sig_e = float(r.get("signal_e", 0.0))

    row_data = r.get("row_data") or {}
    if include_row_data and df_raw is not None and 0 <= s_idx < len(df_raw):
        if (not actual_label or actual_label == "Unknown") and target_col and target_col in df_raw.columns:
            actual_label = str(df_raw.iat[s_idx, df_raw.columns.get_loc(target_col)])
        if not row_data:
            row_series = df_raw.iloc[s_idx]
            row_data = {
                str(k): (
                    None
                    if pd.isna(v)
                    else (
                        int(v)
                        if isinstance(v, (np.integer, int))
                        else (round(float(v), 4) if isinstance(v, (np.floating, float)) else str(v))
                    )
                )
                for k, v in row_series.items()
                if k != target_col
            }

    confidence_val = r.get("confidence")
    if confidence_val is None:
        if oof_probs is not None and s_idx < len(oof_probs) and len(oof_probs[s_idx]) > 0:
            confidence_val = round(float(max(oof_probs[s_idx])), 4)
    else:
        confidence_val = float(confidence_val)

    class_probs = r.get("class_probabilities") or {}
    if not class_probs and oof_probs is not None and s_idx < len(oof_probs) and classes_list:
        row_p = oof_probs[s_idx]
        class_probs = {
            str(c_name): round(float(row_p[c_i]), 4)
            for c_i, c_name in enumerate(classes_list)
            if c_i < len(row_p)
        }

    signal_list = [
        {"id": "signal_a", "name": "Model Uncertainty", "value": round(sig_a, 4), "flagged": sig_a > 0.5},
        {"id": "signal_b", "name": "Neighborhood Disagreement", "value": round(sig_b, 4), "flagged": sig_b > 0.5},
        {"id": "signal_c", "name": "Ensemble Disagreement", "value": round(sig_c, 4), "flagged": sig_c > 0.5},
        {"id": "signal_d", "name": "Feature Outlierness", "value": round(sig_d, 4), "flagged": sig_d > 0.5},
    ]
    if sig_e > 0.0:
        signal_list.append(
            {"id": "signal_e", "name": "Conflicting Duplicates", "value": round(sig_e, 4), "flagged": sig_e > 0.5}
        )

    return {
        "id": rec_id,
        "row_number": s_idx + 1,
        "sample_index": s_idx,
        "observed_label": actual_label,
        "actual_label": actual_label,
        "current_label": actual_label,
        "predicted_label": pred_label,
        "suggested_label": pred_label,
        "confidence": confidence_val,
        "priority": priority_level,
        "priority_level": priority_level,
        "status": status_val,
        "priority_score": round(p_score, 4),
        "error_score": round(e_score, 4),
        "signals": signal_list,
        "signal_scores": {
            "uncertainty": round(sig_a, 4),
            "neighborhood": round(sig_b, 4),
            "disagreement": round(sig_c, 4),
            "outlierness": round(sig_d, 4),
            "conflicting_duplicates": round(sig_e, 4),
        },
        "top_signal": r.get("top_signal", "Model Uncertainty"),
        "explanation": r.get("explanation", "Suspicious label flagged by detection signals."),
        "features": row_data,
        "row_data": row_data,
        "class_probabilities": class_probs,
    }


def _load_lazy_df_context(job_id: str, results: dict) -> tuple[Optional[pd.DataFrame], Optional[str], list]:
    """Load cached DataFrame and target column only when missing row_data needs hydration."""
    classes_list = results.get("classes", [])
    job = job_service.get_job(job_id)
    if job and job.dataset_id:
        ds = dataset_service.get_dataset(job.dataset_id)
        if ds:
            if not classes_list:
                classes_list = ds.classes or []
            try:
                return dataset_service.get_dataframe_cached(ds), ds.target_column, classes_list
            except Exception:
                return None, ds.target_column, classes_list
    return None, None, classes_list


def _build_queue_records(
    job_id: str,
    results: dict,
    limit: Optional[int] = None,
    raw_items: Optional[list] = None,
    include_row_data: bool = True,
) -> list:
    raw_queue = raw_items if raw_items is not None else results.get("ranked_queue", [])
    if limit is not None:
        raw_queue = raw_queue[:limit]

    corrections = {c.get("record_id"): c for c in storage.get_corrections(job_id)}
    classes_list = results.get("classes", [])
    oof_probs = results.get("oof_probs")

    # Lazy DataFrame lookup: ONLY load if at least one item in slice actually needs row_data
    needs_df = include_row_data and any(not r.get("row_data") for r in raw_queue)
    df_raw = None
    target_col = None
    if needs_df:
        df_raw, target_col, classes_list = _load_lazy_df_context(job_id, results)

    image_dataset_id = None
    ds_id = results.get("dataset_id")
    if ds_id:
        ds_obj = dataset_service.get_dataset(ds_id)
        if ds_obj and ds_obj.file_type == "image_zip":
            image_dataset_id = ds_id

    records = []
    for r in raw_queue:
        rec_id = f"rec-{int(r.get('sample_index', 0))}"
        corr = corrections.get(rec_id)
        status_val = (corr.get("status") or corr.get("action") or "pending") if corr else "pending"
        rec_out = _format_queue_record(
            r=r,
            status_val=status_val,
            classes_list=classes_list,
            oof_probs=oof_probs,
            df_raw=df_raw,
            target_col=target_col,
            include_row_data=include_row_data,
        )
        if image_dataset_id is not None:
            rec_out["image_url"] = f"/api/datasets/{image_dataset_id}/images/{rec_out['sample_index']}"
        records.append(rec_out)
    return records


@router.get("/{job_id}/queue", summary="Get Review Queue")
@router.get("/{job_id}/review-queue", summary="Get Review Queue")
def get_review_queue(
    job_id: str,
    page: Annotated[int, Query(ge=1)] = 1,
    pageSize: Annotated[int, Query(ge=1, le=100)] = 10,
    priority: Annotated[Optional[str], Query()] = None,
    status: Annotated[Optional[str], Query()] = None,
    search: Annotated[Optional[str], Query()] = None,
):
    """Paginated review queue candidates (filters before hydrating row dicts for O(pageSize) latency)."""
    job = job_service.get_job(job_id)
    if not job or not job.result_id:
        return {"records": [], "total": 0, "totalPages": 0, "page": page}

    results = storage.get_results(job.result_id)
    if not results:
        return {"records": [], "total": 0, "totalPages": 0, "page": page}

    raw_queue = results.get("ranked_queue", [])
    corrections = {c.get("record_id"): c for c in storage.get_corrections(job_id)}
    classes_list = results.get("classes", [])
    oof_probs = results.get("oof_probs")

    p_filter = priority.lower() if priority else None
    s_filter = status.lower() if status else None
    # Support both UI ("corrected") and backend ("applied") status filters
    if s_filter == "corrected":
        s_filter_set = {"applied", "corrected", "relabel"}
    elif s_filter == "applied":
        s_filter_set = {"applied", "relabel"}
    elif s_filter:
        s_filter_set = {s_filter}
    else:
        s_filter_set = None
    search_lower = search.lower().strip() if search else None

    if p_filter is None and s_filter_set is None and search_lower is None:
        matched_raw = raw_queue
    else:
        matched_raw = []
        for r in raw_queue:
            s_idx, rec_id, actual_label, pred_label, _, _, prio_lvl = _resolve_raw_record_meta(
                r, classes_list, oof_probs
            )
            if p_filter and prio_lvl != p_filter:
                continue
            if s_filter_set:
                corr = corrections.get(rec_id)
                st_val = (corr.get("status") or corr.get("action") or "pending").lower() if corr else "pending"
                if st_val not in s_filter_set:
                    continue
            if search_lower:
                if (
                    search_lower not in rec_id.lower()
                    and search_lower not in str(s_idx + 1)
                    and search_lower not in actual_label.lower()
                    and search_lower not in pred_label.lower()
                ):
                    continue
            matched_raw.append(r)

    total = len(matched_raw)
    total_pages = max(1, (total + pageSize - 1) // pageSize) if total > 0 else 1
    start_idx = (page - 1) * pageSize
    raw_slice = matched_raw[start_idx : start_idx + pageSize]
    paged = _build_queue_records(job_id, results, raw_items=raw_slice, include_row_data=True)

    return {"records": paged, "total": total, "totalPages": total_pages, "page": page}


@router.get("/{job_id}/records/{record_id}", summary="Get Candidate Record Details")
def get_record_details(job_id: str, record_id: str):
    """Get single candidate record for detail inspect view in O(1) formatting."""
    job = job_service.get_job(job_id)
    if not job or not job.result_id:
        raise HTTPException(status_code=404, detail="Job or results not found")

    results = storage.get_results(job.result_id)
    if not results:
        raise HTTPException(status_code=404, detail="Results not found")

    target_idx = int(record_id[4:]) if record_id.startswith("rec-") and record_id[4:].isdigit() else (
        int(record_id) if str(record_id).isdigit() else None
    )
    raw_match = None
    for r in results.get("ranked_queue", []):
        s_idx = int(r.get("sample_index", 0))
        if (target_idx is not None and s_idx == target_idx) or f"rec-{s_idx}" == record_id:
            raw_match = r
            break

    if raw_match is None:
        raise HTTPException(status_code=404, detail=f"Record '{record_id}' not found in review queue")

    formatted = _build_queue_records(job_id, results, raw_items=[raw_match], include_row_data=True)
    return formatted[0]


def _find_raw_record(results: Optional[dict], record_id: str) -> Optional[dict]:
    """Locate a single raw candidate entry by record_id or numeric index in O(N) pointer check."""
    if not results:
        return None
    raw_queue = results.get("ranked_queue", [])
    target_idx = (
        int(record_id[4:])
        if record_id.startswith("rec-") and record_id[4:].isdigit()
        else (int(record_id) if str(record_id).isdigit() else None)
    )
    for r in raw_queue:
        s_idx = int(r.get("sample_index", 0))
        if (target_idx is not None and s_idx == target_idx) or f"rec-{s_idx}" == record_id:
            return r
    return None


@router.post(
    "/{job_id}/records/{record_id}/correct",
    response_model=CorrectionResponse,
    summary="Apply Label Correction",
)
def apply_correction(
    job_id: str,
    record_id: str,
    payload: Optional[CorrectionApplyRequest] = None,
):
    """Log manual human correction, update dataset version, and record audit trail."""
    p = payload or CorrectionApplyRequest(new_label="")
    new_label_val = p.new_label or ""

    # 1. Fetch single record directly without rebuilding all queue rows
    results = storage.get_results(job_id)
    if not results:
        job = job_service.get_job(job_id)
        if job and job.result_id:
            results = storage.get_results(job.result_id)

    raw_match = _find_raw_record(results, record_id)
    matched_rec = (
        _format_queue_record(
            r=raw_match,
            status_val="pending",
            classes_list=(results or {}).get("classes", []),
            oof_probs=(results or {}).get("oof_probs"),
            include_row_data=False,
        )
        if raw_match is not None
        else None
    )

    real_priority = float(matched_rec["priority_score"]) if (matched_rec and matched_rec.get("priority_score") is not None) else None
    real_conf = float(matched_rec["confidence"]) if (matched_rec and matched_rec.get("confidence") is not None) else None
    orig_label_val = p.original_label if (p.original_label and p.original_label != "Unknown") else (matched_rec.get("observed_label", "Unknown") if matched_rec else "Unknown")
    s_idx = int(matched_rec.get("sample_index", 0)) if matched_rec else (int(record_id[4:]) if record_id.startswith("rec-") and record_id[4:].isdigit() else 0)

    # 2. Record in AuditLogger
    audit_logger = storage.get_audit_logger(job_id)
    classes_list = (results or {}).get("classes", [])
    orig_idx = int(orig_label_val) if str(orig_label_val).isdigit() else (classes_list.index(orig_label_val) if orig_label_val in classes_list else 0)
    new_idx = int(new_label_val) if str(new_label_val).isdigit() else (classes_list.index(new_label_val) if new_label_val in classes_list else orig_idx)

    audit_logger.log_action(
        sample_index=s_idx,
        original_label=orig_idx,
        reviewed_label=new_idx,
        confidence=real_conf if real_conf is not None else 0.0,
        reviewer_id=p.reviewer_id or "human",
        reason=p.reason or "Manual correction",
    )

    # 3. Update DatasetVersionManager
    vm = storage.get_version_manager(job_id)
    target_version_id = None
    if "D_0" in vm.versions:
        existing_fixed = [k for k in vm.versions.keys() if k.startswith("D_fixed")]
        v_num = len(existing_fixed) + 1
        source_ver = f"D_fixed_v{v_num - 1}" if v_num > 1 else "D_0"
        target_version_id = f"D_fixed_v{v_num}"
        try:
            vm.apply_corrections(
                source_version_id=source_ver,
                target_version_id=target_version_id,
                corrections={s_idx: new_idx},
                audit_note=f"Sample {s_idx} corrected from {orig_label_val} to {new_label_val} by {p.reviewer_id}",
            )
        except Exception:
            pass

    # 4. Save correction entity with canonical action/status + UI fields
    now_iso = datetime.now(timezone.utc).isoformat()
    corr_record = {
        "id": f"cor-{uuid.uuid4().hex[:6]}",
        "record_id": record_id,
        "sample_index": s_idx,
        "action": "applied",
        "status": "applied",
        "corrected_label": new_label_val,
        "original_label": orig_label_val,
        "notes": p.reason,
        "reason": p.reason,
        "reviewer": p.reviewer_id or "human",
        "reviewer_id": p.reviewer_id or "human",
        "priority_score": round(real_priority, 4) if real_priority is not None else None,
        "confidence": round(real_conf, 4) if real_conf is not None else None,
        "version_id": target_version_id,
        "timestamp": now_iso,
        "corrected_at": now_iso,
    }
    storage.save_correction(job_id, corr_record)

    return {
        "success": True,
        "record_id": record_id,
        "status": "applied",
        "version_id": target_version_id,
    }


def _lookup_record_for_audit(job_id: str, record_id: str) -> tuple[int, float, int, str]:
    """Resolve real sample_index, confidence, original_label_idx, and observed_label in O(1) formatting."""
    job = job_service.get_job(job_id)
    results = storage.get_results(job.result_id) if (job and job.result_id) else None
    raw_match = _find_raw_record(results, record_id)
    if raw_match is not None and results is not None:
        classes_list = results.get("classes", [])
        r = _format_queue_record(
            r=raw_match,
            status_val="pending",
            classes_list=classes_list,
            oof_probs=results.get("oof_probs"),
            include_row_data=False,
        )
        obs_lbl = str(r.get("observed_label", ""))
        obs_idx = int(obs_lbl) if obs_lbl.isdigit() else (classes_list.index(obs_lbl) if obs_lbl in classes_list else 0)
        conf_val = float(r["confidence"]) if r.get("confidence") is not None else 0.0
        return int(r.get("sample_index", 0)), conf_val, obs_idx, obs_lbl
    s_idx = int(record_id[4:]) if record_id.startswith("rec-") and record_id[4:].isdigit() else 0
    return s_idx, 0.0, 0, ""


@router.post("/{job_id}/records/{record_id}/skip", summary="Skip Record")
def skip_record(job_id: str, record_id: str):
    """Skip record."""
    s_idx, real_conf, orig_idx, obs_lbl = _lookup_record_for_audit(job_id, record_id)
    audit_logger = storage.get_audit_logger(job_id)
    audit_logger.log_action(
        sample_index=s_idx,
        original_label=orig_idx,
        reviewed_label=orig_idx,
        confidence=real_conf,
        reviewer_id="human",
        reason="Skipped record review",
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    storage.save_correction(job_id, {
        "id": f"cor-{uuid.uuid4().hex[:6]}",
        "record_id": record_id,
        "sample_index": s_idx,
        "original_label": obs_lbl,
        "corrected_label": obs_lbl,
        "action": "skipped",
        "status": "skipped",
        "reviewer": "human",
        "notes": "Skipped record review",
        "confidence": real_conf,
        "timestamp": now_iso,
        "corrected_at": now_iso,
    })
    return {"success": True, "record_id": record_id, "status": "skipped"}


@router.post("/{job_id}/records/{record_id}/keep", summary="Keep Existing Label")
def keep_record(job_id: str, record_id: str):
    """Mark record label as validated / kept."""
    s_idx, real_conf, orig_idx, obs_lbl = _lookup_record_for_audit(job_id, record_id)
    audit_logger = storage.get_audit_logger(job_id)
    audit_logger.log_action(
        sample_index=s_idx,
        original_label=orig_idx,
        reviewed_label=orig_idx,
        confidence=real_conf,
        reviewer_id="human",
        reason="Kept observed label (verified)",
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    storage.save_correction(job_id, {
        "id": f"cor-{uuid.uuid4().hex[:6]}",
        "record_id": record_id,
        "sample_index": s_idx,
        "original_label": obs_lbl,
        "corrected_label": obs_lbl,
        "action": "kept",
        "status": "kept",
        "reviewer": "human",
        "notes": "Kept observed label (verified)",
        "confidence": real_conf,
        "timestamp": now_iso,
        "corrected_at": now_iso,
    })
    return {"success": True, "record_id": record_id, "status": "kept"}


@router.get("/{job_id}/signals", summary="Get Signals Breakdown")
def get_signals_metadata(job_id: str):
    """Get signal definitions and distribution summaries in O(1) when precomputed."""
    job = job_service.get_job(job_id)
    if not job or not job.result_id:
        return []

    summary_doc = storage.get_results_summary(job.result_id)
    if summary_doc and summary_doc.get("signal_distribution"):
        total_recs = int((summary_doc.get("summary") or {}).get("total_records") or summary_doc.get("total_candidates") or 0)
        dist_map = {item.get("signal"): int(item.get("flagged", 0)) for item in summary_doc["signal_distribution"]}
        return [
            {
                "id": "signal_a",
                "name": "Model Uncertainty (Signal A)",
                "description": "Shannon Entropy, Margin Confidence, and Softmax Discrepancy",
                "flagged_count": dist_map.get("Model Uncertainty", 0),
                "total_count": total_recs,
            },
            {
                "id": "signal_b",
                "name": "Neighborhood Disagreement (Signal B)",
                "description": "k-NN feature-space label mismatch",
                "flagged_count": dist_map.get("Neighborhood Disagreement", 0),
                "total_count": total_recs,
            },
            {
                "id": "signal_c",
                "name": "Ensemble Disagreement (Signal C)",
                "description": "Cross-model consensus variance across LR, RF, XGBoost",
                "flagged_count": dist_map.get("Ensemble Disagreement", 0),
                "total_count": total_recs,
            },
            {
                "id": "signal_d",
                "name": "Geometric Outlierness (Signal D)",
                "description": "Isolation Forest and Local Outlier Factor anomaly scoring",
                "flagged_count": dist_map.get("Feature Outlierness", 0),
                "total_count": total_recs,
            },
            {
                "id": "signal_e",
                "name": "Conflicting Duplicates (Signal E)",
                "description": "Exact and near-duplicate feature instances carrying contradictory labels",
                "flagged_count": dist_map.get("Conflicting Duplicates", 0),
                "total_count": total_recs,
            },
        ]

    results = storage.get_results(job.result_id)
    if not results or "signals" not in results:
        return []
    signals_data = results["signals"]
    return [
        {
            "id": sig_id,
            "name": sig_name,
            "description": sig_desc,
            "flagged_count": int(np.sum(np.asarray(signals_data.get(sig_id, []), dtype=float) > 0.5)),
            "total_count": len(signals_data.get(sig_id, [])),
        }
        for sig_id, sig_name, sig_desc in [
            ("signal_a", "Model Uncertainty (Signal A)", "Shannon Entropy, Margin Confidence, and Softmax Discrepancy"),
            ("signal_b", "Neighborhood Disagreement (Signal B)", "k-NN feature-space label mismatch"),
            ("signal_c", "Ensemble Disagreement (Signal C)", "Cross-model consensus variance across LR, RF, XGBoost"),
            ("signal_d", "Geometric Outlierness (Signal D)", "Isolation Forest and Local Outlier Factor anomaly scoring"),
            ("signal_e", "Conflicting Duplicates (Signal E)", "Exact and near-duplicate feature instances carrying contradictory labels"),
        ]
    ]




@router.get("/{job_id}/corrections", summary="List Job Corrections")
def list_job_corrections(job_id: str):
    """Retrieve history of manual corrections, normalised for the frontend."""
    corrs = storage.get_corrections(job_id)

    # Normalise DB column names → frontend field names
    # DB:  action | reviewer | timestamp | notes | confidence | priority_score
    # FE:  status | reviewer_id | corrected_at | ...
    normalised = []
    for c in corrs:
        normalised.append({
            "id": c.get("id"),
            "record_id": c.get("record_id", ""),
            "original_label": c.get("original_label", ""),
            "corrected_label": c.get("corrected_label", ""),
            # Map action → status (treat "relabel"/"applied" both as "applied")
            "status": c.get("status") or (
                "applied" if c.get("action") in ("applied", "relabel") else c.get("action", "applied")
            ),
            "reviewer_id": c.get("reviewer_id") or c.get("reviewer", "human"),
            # Map timestamp → corrected_at
            "corrected_at": c.get("corrected_at") or c.get("timestamp") or "",
            "confidence": c.get("confidence"),
            "priority_score": c.get("priority_score"),
            "notes": c.get("notes", ""),
        })

    return {"corrections": normalised, "total": len(normalised)}


@router.get("/{job_id}/benchmark", summary="Get Recovery Benchmark")
def get_job_benchmark(job_id: str):
    """Retrieve empirical recovery simulation comparison computed via real model retraining."""
    job = job_service.get_job(job_id)
    if not job or not job.result_id:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' results not found")

    results = storage.get_results_summary(job.result_id) or {}
    base_eval = results.get("baseline_metrics", {})
    base_f1 = float(base_eval.get("mean_f1_macro", base_eval.get("f1_macro", 0.0)))
    base_acc = float(base_eval.get("mean_accuracy", base_eval.get("accuracy", 0.0)))
    base_ba = float(base_eval.get("mean_balanced_accuracy", base_eval.get("balanced_acc", base_f1)))
    base_auc = base_eval.get("mean_auc_roc", base_eval.get("auc_roc"))

    corrs = storage.get_corrections(job_id)
    applied_corrs = [
        c for c in corrs
        if c.get("action") in ["applied", "relabel"] or c.get("status") in ["applied", "relabel"]
    ]
    num_applied = len(applied_corrs)

    # If no corrections have been applied, return honest 0-delta baseline (no fake curves or F1-copied AUC)
    if num_applied == 0:
        metrics_rec = [
            {"name": "Accuracy", "before": round(base_acc, 4), "after": round(base_acc, 4), "delta": 0.0},
            {"name": "F1 Macro", "before": round(base_f1, 4), "after": round(base_f1, 4), "delta": 0.0},
            {"name": "Balanced Accuracy", "before": round(base_ba, 4), "after": round(base_ba, 4), "delta": 0.0},
        ]
        if base_auc is not None:
            metrics_rec.append({"name": "AUC-ROC", "before": round(float(base_auc), 4), "after": round(float(base_auc), 4), "delta": 0.0})
        return {
            "has_corrections": False,
            "corrections_applied": 0,
            "is_computed": True,
            "before": {
                "accuracy": round(base_acc, 4),
                "f1_macro": round(base_f1, 4),
                "balanced_accuracy": round(base_ba, 4),
                "auc_roc": round(float(base_auc), 4) if base_auc is not None else None,
            },
            "after": {
                "accuracy": round(base_acc, 4),
                "f1_macro": round(base_f1, 4),
                "balanced_accuracy": round(base_ba, 4),
                "auc_roc": round(float(base_auc), 4) if base_auc is not None else None,
            },
            "budget_curves": [],
            "metrics_recovery": metrics_rec,
            "summary": "No corrections applied yet. Review and correct suspicious labels in the Review Queue to run empirical retraining.",
        }

    # Check cache first for instant responses
    cached = storage.get_benchmark_cache(job_id, num_applied)
    if cached:
        return cached

    # Retrieve job arrays to perform real empirical retraining
    job_arrays = storage.get_job_arrays(job_id)
    if job_arrays and "X" in job_arrays and "y" in job_arrays:
        X_clean = job_arrays["X"]
        y_before = job_arrays["y"]
        le = job_arrays.get("label_encoder")

        applied_pairs = []
        y_fixed = y_before.copy()
        classes_list = results.get("classes", [])
        for c in applied_corrs:
            s_idx = c.get("sample_index")
            if s_idx is None:
                r_id = str(c.get("record_id", ""))
                if r_id.startswith("rec-") and r_id[4:].isdigit():
                    s_idx = int(r_id[4:])
            if s_idx is not None and 0 <= s_idx < len(y_fixed):
                new_lbl_str = str(c.get("corrected_label"))
                if le is not None and hasattr(le, "transform") and new_lbl_str in getattr(le, "classes_", []):
                    new_idx = int(le.transform([new_lbl_str])[0])
                elif new_lbl_str.isdigit() and int(new_lbl_str) < len(classes_list):
                    new_idx = int(new_lbl_str)
                elif new_lbl_str in classes_list:
                    new_idx = classes_list.index(new_lbl_str)
                else:
                    new_idx = y_before[s_idx]
                y_fixed[s_idx] = new_idx
                p_val = float(c["priority_score"]) if c.get("priority_score") is not None else 0.0
                applied_pairs.append((int(s_idx), int(new_idx), p_val))

        applied_pairs.sort(key=lambda item: -item[2])

        # Run real DownstreamRetrainer cross-validation (cache baseline & omit intermediate AUC for speed)
        try:
            n_cv_folds = 2 if len(y_before) > 20000 else 3
            retrainer = DownstreamRetrainer(random_state=42, n_folds=n_cv_folds, model_names=["logistic_regression"], n_jobs=1)

            before_metrics = storage.get_benchmark_baseline(job_id)
            if not before_metrics:
                before_metrics = retrainer.evaluate_single_model("logistic_regression", X_clean, y_before, include_auc=True)
                storage.set_benchmark_baseline(job_id, before_metrics)

            after_metrics = retrainer.evaluate_single_model("logistic_regression", X_clean, y_fixed, include_auc=True)

            b_acc = float(before_metrics.get("accuracy", base_acc))
            b_f1 = float(before_metrics.get("f1_macro", base_f1))
            b_ba = float(before_metrics.get("balanced_acc", base_ba))
            b_auc = float(before_metrics["auc_roc"]) if "auc_roc" in before_metrics else None

            a_acc = float(after_metrics.get("accuracy", b_acc))
            a_f1 = float(after_metrics.get("f1_macro", b_f1))
            a_ba = float(after_metrics.get("balanced_acc", b_ba))
            a_auc = float(after_metrics["auc_roc"]) if "auc_roc" in after_metrics else None

            d_acc = round(a_acc - b_acc, 4)
            d_f1 = round(a_f1 - b_f1, 4)
            d_ba = round(a_ba - b_ba, 4)
            d_auc = round(a_auc - b_auc, 4) if (a_auc is not None and b_auc is not None) else None

            # Real empirical budget curve checkpoints across applied corrections vs averaged random draws
            n_total = len(y_before)
            n_pairs = len(applied_pairs)
            step_counts = [int(round(frac * n_pairs)) for frac in [0.0, 0.25, 0.50, 0.75, 1.0]]
            eval_cache: Dict[int, Dict[str, float]] = {
                0: {"priority_f1": b_f1, "random_f1": b_f1},
            }
            rng = np.random.default_rng(42)
            corr_lookup = {s_i: n_i for s_i, n_i, _ in applied_pairs}
            n_rand_draws = 2 if n_total > 20000 else 3
            budget_curves = []
            for k_step in step_counts:
                if k_step == 0:
                    p_f1, r_f1 = b_f1, b_f1
                elif k_step in eval_cache:
                    p_f1 = eval_cache[k_step]["priority_f1"]
                    r_f1 = eval_cache[k_step]["random_f1"]
                else:
                    if k_step == n_pairs:
                        p_f1 = a_f1
                    else:
                        y_partial = y_before.copy()
                        for s_i, n_i, _ in applied_pairs[:k_step]:
                            y_partial[s_i] = n_i
                        p_f1 = float(retrainer.evaluate_single_model("logistic_regression", X_clean, y_partial, include_auc=False)["f1_macro"])

                    rand_f1s = []
                    for _ in range(n_rand_draws):
                        rand_idx = rng.choice(n_total, size=min(k_step, n_total), replace=False)
                        y_rand = y_before.copy()
                        for ri in rand_idx:
                            if int(ri) in corr_lookup:
                                y_rand[int(ri)] = corr_lookup[int(ri)]
                        if np.array_equal(y_rand, y_before):
                            rand_f1s.append(b_f1)
                        else:
                            rand_f1s.append(float(retrainer.evaluate_single_model("logistic_regression", X_clean, y_rand, include_auc=False)["f1_macro"]))
                    r_f1 = float(np.mean(rand_f1s))
                    eval_cache[k_step] = {"priority_f1": p_f1, "random_f1": r_f1}

                budget_curves.append({
                    "budget_pct": round((k_step / max(1, n_total)) * 100, 2),
                    "reviewed_count": k_step,
                    "priority_f1": round(p_f1, 4),
                    "random_f1": round(r_f1, 4),
                })

            metrics_recovery = [
                {"name": "Accuracy", "before": round(b_acc, 4), "after": round(a_acc, 4), "delta": d_acc},
                {"name": "F1 Macro", "before": round(b_f1, 4), "after": round(a_f1, 4), "delta": d_f1},
                {"name": "Balanced Accuracy", "before": round(b_ba, 4), "after": round(a_ba, 4), "delta": d_ba},
            ]
            if b_auc is not None and a_auc is not None and d_auc is not None:
                metrics_recovery.append(
                    {"name": "AUC-ROC", "before": round(b_auc, 4), "after": round(a_auc, 4), "delta": d_auc}
                )

            benchmark_payload = {
                "has_corrections": True,
                "corrections_applied": num_applied,
                "is_computed": True,
                "before": {
                    "accuracy": round(b_acc, 4),
                    "f1_macro": round(b_f1, 4),
                    "balanced_accuracy": round(b_ba, 4),
                    "auc_roc": round(b_auc, 4) if b_auc is not None else None,
                },
                "after": {
                    "accuracy": round(a_acc, 4),
                    "f1_macro": round(a_f1, 4),
                    "balanced_accuracy": round(a_ba, 4),
                    "auc_roc": round(a_auc, 4) if a_auc is not None else None,
                },
                "budget_curves": budget_curves,
                "metrics_recovery": metrics_recovery,
                "summary": f"Real retraining evaluation ({n_cv_folds}-fold CV) across {num_applied} corrected sample{'s' if num_applied != 1 else ''}. F1 Macro changed by {d_f1:+.4f}.",
            }
            storage.set_benchmark_cache(job_id, num_applied, benchmark_payload)
            return benchmark_payload
        except Exception:
            pass

    # Honest unavailable state if retraining arrays cannot be loaded
    return {
        "has_corrections": True,
        "corrections_applied": num_applied,
        "is_computed": False,
        "before": None,
        "after": None,
        "budget_curves": [],
        "metrics_recovery": [],
        "summary": "Empirical retraining metrics not available for this job.",
    }


def _apply_saved_corrections_to_df(df: pd.DataFrame, target_col: str, corrections: list) -> pd.DataFrame:
    """Apply persisted SQLite 'applied'/'relabel' corrections onto DataFrame rows in O(len(applied))."""
    if not target_col or target_col not in df.columns:
        return df
    n_rows = len(df)
    col_dtype = df[target_col].dtype
    for corr in corrections:
        st_val = corr.get("status") or corr.get("action")
        if st_val not in ("applied", "relabel"):
            continue
        new_label = corr.get("corrected_label")
        s_idx = corr.get("sample_index")
        if s_idx is None:
            rec_id = str(corr.get("record_id", ""))
            if rec_id.startswith("rec-") and rec_id[4:].isdigit():
                s_idx = int(rec_id[4:])
        if s_idx is not None and new_label is not None and 0 <= int(s_idx) < n_rows:
            val_to_set = new_label
            if pd.api.types.is_integer_dtype(col_dtype):
                try:
                    val_to_set = int(val_to_set)
                except (ValueError, TypeError):
                    df[target_col] = df[target_col].astype(object)
                    col_dtype = df[target_col].dtype
            elif pd.api.types.is_float_dtype(col_dtype):
                try:
                    val_to_set = float(val_to_set)
                except (ValueError, TypeError):
                    df[target_col] = df[target_col].astype(object)
                    col_dtype = df[target_col].dtype
            df.at[int(s_idx), target_col] = val_to_set
    return df


@router.get(
    "/{job_id}/export/csv",
    summary="Export Corrected Dataset",
    description="Export current dataset (with all applied corrections) as a CSV with formula injection sanitization.",
)
def export_dataset_csv(job_id: str):
    """Export dataset in CSV format with formula injection sanitization."""
    job = job_service.get_job(job_id)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found.",
        )

    dataset = dataset_service.get_dataset(job.dataset_id)
    if not dataset:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Dataset '{job.dataset_id}' not found.",
        )

    # Load base DataFrame copy
    df = dataset_service.load_dataframe(dataset)
    target_col = dataset.target_column or "target"

    # Apply any in-memory VersionManager snapshot if newer than D_0, plus persistent SQLite corrections
    vm = storage.get_version_manager(job_id)
    fixed_keys = [k for k in vm.versions.keys() if k.startswith("D_fixed")]
    if fixed_keys:
        latest_ver = vm.versions[fixed_keys[-1]]
        y_latest = latest_ver.get("y") if isinstance(latest_ver, dict) else getattr(latest_ver, "y", None)
        if y_latest is not None and len(y_latest) == len(df):
            job_arrays = storage.get_job_arrays(job_id)
            le = job_arrays.get("label_encoder") if job_arrays else None
            if le is not None and hasattr(le, "inverse_transform"):
                try:
                    df[target_col] = le.inverse_transform(y_latest)
                except Exception:
                    df[target_col] = y_latest
            else:
                df[target_col] = y_latest
    _apply_saved_corrections_to_df(df, target_col, storage.get_corrections(job_id))

    # Sanitize for formula injection (T1.5)
    from labellens.data.adapters.csv_adapter import sanitize_formula_injection
    df_sanitized = sanitize_formula_injection(df)

    csv_data = df_sanitized.to_csv(index=False)
    safe_name = dataset.name.replace(" ", "_").lower()
    filename = f"{safe_name}_corrected.csv"

    return Response(
        content=csv_data,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.post("/{job_id}/correct-all-high", summary="Bulk Correct by Priority Level")
async def correct_all_high(job_id: str, payload: dict = Body(default=None)):
    """
    Automatically apply the model-predicted label as the correction for all
    pending records at the requested priority level (default: 'high').
    Only corrects records where actual_label != predicted_label.
    Body: { "priority": "high" | "medium" }
    """
    p = payload or {}
    target_priority = str(p.get("priority", "high")).lower()
    if target_priority not in ("high", "medium"):
        raise HTTPException(status_code=400, detail="priority must be 'high' or 'medium'")

    job = job_service.get_job(job_id)
    if not job or not job.result_id:
        raise HTTPException(status_code=404, detail="Job not found or has no results.")

    results = storage.get_results(job.result_id)
    if not results:
        raise HTTPException(status_code=404, detail="Results not found for this job.")

    raw_queue = results.get("ranked_queue", [])
    classes_list = results.get("classes", [])
    oof_probs = results.get("oof_probs")
    existing_by_rec = {
        c.get("record_id"): (c.get("status") or c.get("action") or "pending")
        for c in storage.get_corrections(job_id)
    }

    now_iso = datetime.now(timezone.utc).isoformat()
    batch_to_save = []
    corrected_ids = []
    for r in raw_queue:
        s_idx, rec_id, actual_label, pred_label, p_score, _, prio_lvl = _resolve_raw_record_meta(
            r, classes_list, oof_probs
        )
        if prio_lvl == target_priority and actual_label != pred_label and existing_by_rec.get(rec_id, "pending") == "pending":
            batch_to_save.append({
                "id": f"cor-{uuid.uuid4().hex[:6]}",
                "record_id": rec_id,
                "sample_index": s_idx,
                "action": "applied",
                "status": "applied",
                "corrected_label": pred_label,
                "original_label": actual_label,
                "notes": f"Bulk auto-correction: {target_priority}-priority mismatch (predicted label applied)",
                "reason": f"Bulk auto-correction: {target_priority}-priority mismatch (predicted label applied)",
                "reviewer": "auto-bulk",
                "priority_score": round(p_score, 4),
                "timestamp": now_iso,
            })
            corrected_ids.append(rec_id)

    storage.save_corrections_batch(job_id, batch_to_save)

    return {
        "success": True,
        "corrected_count": len(corrected_ids),
        "priority": target_priority,
        "record_ids": corrected_ids[:500],
        "message": f"Applied predicted labels as corrections for {len(corrected_ids)} {target_priority}-priority mismatch record(s).",
    }


@router.get("/{job_id}/download-corrected-csv", summary="Download Corrected Dataset CSV")
async def download_corrected_csv(job_id: str):
    """
    Return the original dataset with all 'applied' corrections merged in -
    the target column of each corrected row is overwritten with corrected_label.
    Streamed as a downloadable CSV file attachment.
    """
    import io
    from fastapi.responses import StreamingResponse

    job = job_service.get_job(job_id)
    if not job or not job.result_id:
        raise HTTPException(status_code=404, detail="Job not found or has no results.")

    ds = dataset_service.get_dataset(job.dataset_id) if job.dataset_id else None
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    try:
        df = dataset_service.load_dataframe(ds)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load dataset: {e}")

    target_col = ds.target_column
    corrections = storage.get_corrections(job_id)
    _apply_saved_corrections_to_df(df, target_col, corrections)

    csv_buffer = io.StringIO()
    df.to_csv(csv_buffer, index=False)
    csv_buffer.seek(0)

    filename = f"{ds.name.replace(' ', '_')}_corrected_{job_id[:8]}.csv"
    return StreamingResponse(
        iter([csv_buffer.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
