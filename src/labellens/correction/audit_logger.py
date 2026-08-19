"""
Audit Logger for emitting human-review trails and decision logs.
"""

from typing import List, Dict, Any
from datetime import datetime, timezone
import json
import pandas as pd


class AuditLogger:
    """Maintains immutable audit records of all label modifications and reviewer actions."""

    def __init__(self):
        self.logs: List[Dict[str, Any]] = []

    def log_action(
        self,
        sample_index: int,
        original_label: int,
        reviewed_label: int,
        confidence: float,
        reviewer_id: str = "human_expert",
        reason: str = "",
    ) -> None:
        """Record an individual label inspection or modification."""
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "sample_index": int(sample_index),
            "original_label": int(original_label),
            "reviewed_label": int(reviewed_label),
            "is_modified": bool(original_label != reviewed_label),
            "confidence": float(confidence),
            "reviewer_id": reviewer_id,
            "reason": reason,
        }
        self.logs.append(record)

    def export_to_dataframe(self) -> pd.DataFrame:
        """Export all logged events as a structured DataFrame."""
        return pd.DataFrame(self.logs)

    def save_json(self, file_path: str) -> None:
        """Save audit trail to JSON file."""
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(self.logs, f, indent=2)
