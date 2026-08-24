"""
High-Level Baseline Orchestrator (Owner: Paras - TASK-002).
Runs baseline multi-family modeling, generates OOF probabilities, and evaluates metrics.
"""

from typing import Dict, Any, Optional, Union
import numpy as np
import pandas as pd

from labellens.config.schema import PipelineConfig, BaselineConfig
from labellens.modeling.models import get_baseline_models
from labellens.modeling.oof import OutOfFoldEstimator, validate_oof_probabilities, compute_model_metrics


def run_baseline(
    X: Union[np.ndarray, pd.DataFrame],
    y: Union[np.ndarray, pd.Series],
    config: Optional[Union[PipelineConfig, BaselineConfig]] = None,
    preprocessor: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run baseline modeling and compute OOF probability matrices.

    Args:
        X: Feature array or DataFrame of shape (N, D).
        y: Target label array or Series of shape (N,).
        config: Optional PipelineConfig or BaselineConfig.
        preprocessor: Optional DataPreprocessor for fold-level fitting (leakage-free).

    Returns:
        Dictionary containing:
            - 'oof_probs': (N, C) ensemble probability matrix.
            - 'all_model_oof': dict strictly containing {'lr', 'rf', 'xgb'} -> (N, C) arrays.
            - 'metrics': dictionary of performance metrics for all models and ensemble.
            - 'fold_assignments': (N,) array of fold indices.
            - 'oof_pred_labels': dict of hard predicted labels for each model and ensemble.
            - 'leakage_free_preprocessing': bool.
    """
    n_splits = 5
    random_state = 42
    ensemble_method = "mean"

    if isinstance(config, PipelineConfig):
        n_splits = config.n_folds
        random_state = config.random_state
        ensemble_method = config.baseline.ensemble_method
    elif isinstance(config, BaselineConfig):
        n_splits = config.n_splits
        random_state = config.random_state
        ensemble_method = config.ensemble_method

    models = get_baseline_models(random_state=random_state)
    estimator = OutOfFoldEstimator(
        n_splits=n_splits,
        random_state=random_state,
        ensemble_method=ensemble_method,
    )

    return estimator.fit_predict(
        X=X,
        y=y,
        models=models,
        preprocessor=preprocessor,
    )
