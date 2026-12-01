"""
Dataset Version Manager for tracking iterative correction states.
"""

from typing import Any, Dict, Optional, Sequence, Union
import numpy as np
from labellens.correction.label_corrector import apply_label_corrections


class DatasetVersionManager:
    """Manages immutable dataset snapshots across correction iterations (e.g. D_0, D_fixed)."""

    def __init__(self):
        self.versions: Dict[str, Dict[str, Any]] = {}

    def register_version(
        self,
        version_id: str,
        X: np.ndarray,
        y: np.ndarray,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Save a frozen dataset version state."""
        self.versions[version_id] = {
            "version_id": version_id,
            "X": X.copy(),
            "y": y.copy(),
            "n_samples": len(y),
            "metadata": metadata or {},
        }

    def apply_corrections(
        self,
        source_version_id: str,
        target_version_id: str,
        corrections: Union[Sequence[Dict[str, Any]], Dict[int, int]],
        audit_note: str = "",
    ) -> Dict[str, Any]:
        """Apply index-level label corrections and register a new dataset version state."""
        if source_version_id not in self.versions:
            raise KeyError(f"Source version '{source_version_id}' not registered.")

        src = self.versions[source_version_id]

        meta = dict(src.get("metadata", {}))
        if audit_note:
            meta["audit_note"] = audit_note

        X_corr, y_corr, version_meta = apply_label_corrections(
            X=src["X"],
            y=src["y"],
            corrections=corrections,
            metadata=meta,
            parent_version=source_version_id,
            target_version=target_version_id,
        )

        version_meta["num_corrections"] = version_meta["num_corrections_applied"]
        self.register_version(target_version_id, X_corr, y_corr, version_meta)
        return self.versions[target_version_id]

    def get_version(self, version_id: str) -> Dict[str, Any]:
        """Retrieve dataset version."""
        if version_id not in self.versions:
            raise KeyError(f"Version '{version_id}' not registered.")
        return self.versions[version_id]

    def get_latest_version(self) -> Optional[Dict[str, Any]]:
        """Retrieve the latest registered dataset version."""
        if not self.versions:
            return None
        latest_key = list(self.versions.keys())[-1]
        return self.versions[latest_key]
