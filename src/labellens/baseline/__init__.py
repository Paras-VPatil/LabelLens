"""
Module 2: Baseline Modeling & Out-Of-Fold Estimation (Owner: Paras).
Trains diverse models (LogReg, Random Forest, XGBoost) and produces out-of-fold
predicted class probability matrices P(Y|X).
"""

from labellens.baseline.models import get_baseline_models
from labellens.baseline.oof_estimator import OutOfFoldEstimator

__all__ = ["get_baseline_models", "OutOfFoldEstimator"]
