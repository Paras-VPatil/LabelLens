"""
Week 4: Dataset Correction & Versioning Engine (Owner: Sarthak).
Applies label corrections, tracks dataset version states (D_0 -> D_fixed), and emits structured audit logs.
"""

from labellens.correction.label_corrector import (
    apply_label_corrections,
    save_corrected_dataset,
)
from labellens.correction.versioning import DatasetVersionManager
from labellens.correction.audit_logger import AuditLogger

__all__ = [
    "apply_label_corrections",
    "save_corrected_dataset",
    "DatasetVersionManager",
    "AuditLogger",
]
