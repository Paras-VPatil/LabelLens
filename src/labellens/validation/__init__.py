"""
Signal Validation Engine (Owner: Samruddhi).
Evaluates Signals A, B, C, D against ground-truth noise injection masks.
Logs Precision@K, Recall, and ROC-AUC for error detection.
"""

from labellens.validation.metrics import compute_precision_at_k, compute_roc_auc
from labellens.validation.signal_validator import SignalValidationEngine

__all__ = ["compute_precision_at_k", "compute_roc_auc", "SignalValidationEngine"]
