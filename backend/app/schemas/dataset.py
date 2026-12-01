"""
Pydantic Schemas for Dataset Ingestion and Validation.
"""

from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field


class DatasetCreateJSON(BaseModel):
    """Schema for registering a dataset via JSON path or built-in identifier."""

    name: Optional[str] = None
    file_path: Optional[str] = None
    builtin_name: Optional[str] = None  # e.g., 'breast_cancer', 'wine', 'adult'
    target_column: Optional[str] = None
    task_type: Optional[str] = None


class DatasetResponse(BaseModel):
    """Dataset metadata response schema."""

    id: str
    name: str
    filename: str
    file_type: str = "csv"
    target_column: Optional[str] = None
    task_type: Optional[str] = None
    num_rows: int = 0
    num_features: int = 0
    size_bytes: int = 0
    classes: List[str] = Field(default_factory=list)
    class_distribution: Dict[str, int] = Field(default_factory=dict)
    column_distributions: Dict[str, Dict[str, int]] = Field(default_factory=dict)
    numeric_columns: List[str] = Field(default_factory=list)
    categorical_columns: List[str] = Field(default_factory=list)
    missing_values_per_column: Dict[str, int] = Field(default_factory=dict)
    total_missing_cells: int = 0
    created_at: str
    status: str = "ready"
    error_message: Optional[str] = None

    model_config = {
        "protected_namespaces": (),
    }


class DatasetListResponse(BaseModel):
    """Schema for listing datasets."""

    total: int
    datasets: List[DatasetResponse]


class DatasetValidateResponse(BaseModel):
    """Validation audit response."""

    dataset_id: str
    is_valid: bool
    num_samples: int
    num_features: int
    task_type: str
    num_classes: Optional[int] = None
    target_distribution: Dict[str, int] = Field(default_factory=dict)
    missing_cells: int = 0
    issues: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    checked_at: Optional[str] = None
