"""
Signal Validator running comparative performance evaluations across all detection signals.
"""

from typing import Dict, List
import pandas as pd
import numpy as np
from labellens.validation.metrics import (
    compute_precision_at_k,
    compute_recall_at_k,
    compute_roc_auc,
    compute_pr_auc,
)


class SignalValidationEngine:
    """Evaluates Signal A, B, C, D precision, recall and AUC against ground truth noise masks."""

    def evaluate_signals(
        self,
        signals_dict: Dict[str, np.ndarray],
        noise_mask: np.ndarray,
        k_percentages: List[float] = [0.05, 0.10, 0.20],
    ) -> pd.DataFrame:
        """Benchmark all signals against the ground truth noise mask.

        Args:
            signals_dict: Mapping of signal names to score arrays (N,).
            noise_mask: Boolean ground truth error array (N,).
            k_percentages: Percentages of dataset size to evaluate Top-K metrics.

        Returns:
            DataFrame containing comparative performance summary table.
        """
        n_samples = len(noise_mask)
        records = []

        for signal_name, scores in signals_dict.items():
            roc_auc = compute_roc_auc(noise_mask, scores)
            pr_auc = compute_pr_auc(noise_mask, scores)

            row = {
                "signal": signal_name,
                "roc_auc": round(roc_auc, 4),
                "pr_auc": round(pr_auc, 4),
            }

            for p in k_percentages:
                k = int(np.round(n_samples * p))
                p_at_k = compute_precision_at_k(noise_mask, scores, k)
                r_at_k = compute_recall_at_k(noise_mask, scores, k)
                row[f"precision@{int(p*100)}%"] = round(p_at_k, 4)
                row[f"recall@{int(p*100)}%"] = round(r_at_k, 4)

            records.append(row)

        return pd.DataFrame(records)
