"""
Dataset Management API Endpoints.
Conforms to TASK 1 Contract:
  POST /datasets -> Upload dataset (multipart or JSON)
  GET  /datasets -> List datasets
  GET  /datasets/{id} -> Get dataset details
  DELETE /datasets/{id} -> Delete dataset
  POST /datasets/{id}/validate -> Validate dataset
"""

from typing import Optional, List, Union
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Query, status
from fastapi.responses import JSONResponse, Response

from backend.app.schemas.dataset import (
    DatasetResponse,
    DatasetListResponse,
    DatasetValidateResponse,
    DatasetCreateJSON,
)
from backend.app.services.dataset_service import dataset_service

router = APIRouter(prefix="/datasets", tags=["Datasets"])


@router.post(
    "",
    response_model=DatasetResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload or Register Dataset",
    description="Upload a CSV/Parquet dataset file with optional target column and task type specifications.",
)
async def upload_dataset(
    file: Optional[UploadFile] = File(None),
    target_column: Optional[str] = Form(None),
    task_type: Optional[str] = Form(None),
    dataset_name: Optional[str] = Form(None),
):
    """Upload dataset via multipart form-data."""
    if file is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File upload is required. Please provide a .csv or .parquet file.",
        )

    try:
        file_bytes = await file.read()
        dataset = dataset_service.upload_dataset(
            file_bytes=file_bytes,
            filename=file.filename,
            target_column=target_column,
            task_type=task_type,
            dataset_name=dataset_name,
        )
        return dataset
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Failed to ingest dataset: {str(e)}",
        )


@router.post(
    "/upload",
    response_model=DatasetResponse,
    status_code=status.HTTP_201_CREATED,
    include_in_schema=False,
)
async def upload_dataset_alias(
    file: Optional[UploadFile] = File(None),
    target_column: Optional[str] = Form(None),
    task_type: Optional[str] = Form(None),
    dataset_name: Optional[str] = Form(None),
):
    """Alias for /datasets to match frontend client expectations."""
    return await upload_dataset(
        file=file,
        target_column=target_column,
        task_type=task_type,
        dataset_name=dataset_name,
    )


@router.post(
    "/register",
    response_model=DatasetResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register Local/Built-in Dataset",
)
async def register_dataset_json(payload: DatasetCreateJSON):
    """Register dataset from local file path or built-in identifier."""
    try:
        if payload.builtin_name:
            df = dataset_service.loader.load_builtin_dataset(payload.builtin_name)
            # Create in-memory or save to upload directory
            csv_bytes = df.to_csv(index=False).encode("utf-8")
            dataset = dataset_service.upload_dataset(
                file_bytes=csv_bytes,
                filename=f"{payload.builtin_name}.csv",
                target_column=payload.target_column or "target",
                task_type=payload.task_type,
                dataset_name=payload.name or payload.builtin_name.replace("_", " ").title(),
            )
            return dataset
        elif payload.file_path:
            dataset = dataset_service.register_from_path(
                file_path=payload.file_path,
                name=payload.name,
                target_column=payload.target_column,
                task_type=payload.task_type,
            )
            return dataset
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Either file_path or builtin_name must be provided in JSON payload.",
            )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Registration failed: {str(e)}",
        )


@router.get(
    "",
    response_model=DatasetListResponse,
    summary="List Datasets",
    description="Retrieve all uploaded and registered datasets.",
)
async def list_datasets():
    """List all available datasets."""
    datasets = dataset_service.list_datasets()
    return {"total": len(datasets), "datasets": datasets}


@router.get(
    "/{dataset_id}",
    response_model=DatasetResponse,
    summary="Get Dataset Details",
    description="Retrieve metadata, profiling statistics, and schema for a specific dataset.",
)
async def get_dataset(dataset_id: str):
    """Get metadata for a specific dataset."""
    dataset = dataset_service.get_dataset(dataset_id)
    if not dataset:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Dataset with ID '{dataset_id}' not found.",
        )
    return dataset


@router.delete(
    "/{dataset_id}",
    summary="Delete Dataset",
    description="Delete a dataset and remove any uploaded files.",
)
async def delete_dataset(dataset_id: str):
    """Delete dataset by ID."""
    success = dataset_service.delete_dataset(dataset_id)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Dataset with ID '{dataset_id}' not found.",
        )
    return {"status": "deleted", "dataset_id": dataset_id}


@router.post(
    "/{dataset_id}/validate",
    response_model=DatasetValidateResponse,
    summary="Validate Dataset Integrity",
    description="Perform validation audit on row count, target distribution, and feature matrix.",
)
async def validate_dataset(dataset_id: str):
    """Audit and validate dataset quality."""
    try:
        report = dataset_service.validate_dataset(dataset_id)
        return report
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Validation failed: {str(e)}",
        )

@router.get(
    "/{dataset_id}/profile-target",
    summary="Profile Target Column",
    description="Get real class distribution and task type recommendations for a specific target column.",
)
async def profile_target_column(dataset_id: str, target_column: str = Query(..., description="Target column to profile")):
    """Dynamically profile a target column and return real class distribution."""
    dataset = dataset_service.get_dataset(dataset_id)
    if not dataset:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Dataset with ID '{dataset_id}' not found.",
        )
    try:
        return dataset_service.profile_target_column(dataset, target_column)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )


@router.get(
    "/{dataset_id}/images/{sample_index}",
    summary="Get Image Sample Preview",
    description="Serve original image bytes from an uploaded image_zip dataset for visual review.",
)
async def get_dataset_image(dataset_id: str, sample_index: int):
    """Serve raw image bytes for a sample in an image archive dataset."""
    dataset = dataset_service.get_dataset(dataset_id)
    if not dataset:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Dataset '{dataset_id}' not found.")
    try:
        img_bytes, mime_type = dataset_service.get_image_bytes(dataset, sample_index)
        return Response(content=img_bytes, media_type=mime_type)
    except (ValueError, IndexError) as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Failed to load image: {e}")
