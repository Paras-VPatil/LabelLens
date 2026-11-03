"""
Dataset Domain Model.
"""

from enum import Enum
from typing import Optional, List, Dict, Any
from datetime import datetime, timezone
from pydantic import BaseModel, Field


class DatasetStatus(str, Enum):
    UPLOADED = "uploaded"
    PROFILING = "profiling"
    READY = "ready"
    ERROR = "error"


class DatasetModel(BaseModel):
    """Internal dataset entity representation."""

    id: str
    name: str
    filename: str
    file_path: str
    file_type: str = "csv"  # csv, parquet, builtin
    size_bytes: int = 0
    target_column: Optional[str] = None
    task_type: Optional[str] = None  # binary, multiclass
    num_rows: int = 0
    num_features: int = 0
    classes: List[str] = Field(default_factory=list)
    class_distribution: Dict[str, int] = Field(default_factory=dict)
    column_distributions: Dict[str, Dict[str, int]] = Field(default_factory=dict)
    numeric_columns: List[str] = Field(default_factory=list)
    categorical_columns: List[str] = Field(default_factory=list)
    missing_values_per_column: Dict[str, int] = Field(default_factory=dict)
    total_missing_cells: int = 0
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    status: DatasetStatus = DatasetStatus.READY
    error_message: Optional[str] = None

    model_config = {
        "protected_namespaces": (),
        "use_enum_values": True,
    }
