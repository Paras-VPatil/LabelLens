"""
Evaluation metrics for error detection signals.
"""

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


def compute_precision_at_k(y_true_mask: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Compute Precision@K: fraction of top-K scored instances that are true label errors."""
    if k <= 0:
        return 0.0
    k = min(k, len(scores))
    top_k_indices = np.argsort(scores)[::-1][:k]
    return float(np.mean(y_true_mask[top_k_indices]))


def compute_recall_at_k(y_true_mask: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Compute Recall@K: fraction of all true errors captured in top-K scored instances."""
    total_errors = np.sum(y_true_mask)
    if total_errors == 0:
        return 0.0
    k = min(k, len(scores))
    top_k_indices = np.argsort(scores)[::-1][:k]
    captured_errors = np.sum(y_true_mask[top_k_indices])
    return float(captured_errors / total_errors)


def compute_roc_auc(y_true_mask: np.ndarray, scores: np.ndarray) -> float:
    """Compute ROC-AUC for error ranking against binary noise mask."""
    if len(np.unique(y_true_mask)) < 2:
        return 0.5
    return float(roc_auc_score(y_true_mask, scores))


def compute_pr_auc(y_true_mask: np.ndarray, scores: np.ndarray) -> float:
    """Compute Area Under Precision-Recall Curve (PR-AUC)."""
    if len(np.unique(y_true_mask)) < 2:
        return 0.0
    return float(average_precision_score(y_true_mask, scores))
