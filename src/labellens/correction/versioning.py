"""
Dataset Version Manager for tracking iterative correction states.
"""

from typing import Dict, Any, Optional
import numpy as np
import pandas as pd


class DatasetVersionManager:
    """Manages immutable dataset snapshots across correction iterations (e.g. D_0, D_corr_5%, D_fixed)."""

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
        corrections_map: Dict[int, int],
        audit_note: str = "",
    ) -> Dict[str, Any]:
        """Apply index-level label corrections and emit a new dataset version."""
        if source_version_id not in self.versions:
            raise KeyError(f"Source version '{source_version_id}' not registered.")

        src = self.versions[source_version_id]
        new_y = src["y"].copy()

        for idx, new_label in corrections_map.items():
            new_y[idx] = new_label

        metadata = {
            "parent_version": source_version_id,
            "num_corrections": len(corrections_map),
            "audit_note": audit_note,
        }

        self.register_version(target_version_id, src["X"], new_y, metadata)
        return self.versions[target_version_id]

    def get_version(self, version_id: str) -> Dict[str, Any]:
        """Retrieve dataset version."""
        return self.versions[version_id]
