"""
LabelLens Pipeline: Unified End-to-End Execution Pipeline.
"""

from typing import Dict, Any, Optional
import numpy as np
import pandas as pd

from labellens.config.loader import load_config
from labellens.config.schema import PipelineConfig
from labellens.ingestion.loader import DataLoader
from labellens.ingestion.profiler import DataProfiler
from labellens.ingestion.preprocessor import DataPreprocessor
from labellens.baseline.oof_estimator import OutOfFoldEstimator
from labellens.signals.signal_extractor import SignalExtractor
from labellens.prioritization.priority_engine import PriorityRankingEngine
from labellens.correction.versioning import DatasetVersionManager
from labellens.evaluation.retrainer import DownstreamRetrainer
from labellens.utils.logger import get_logger


class LabelLensPipeline:
    """End-to-End Adaptive Label-Error Detection & Prioritization Engine."""

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or load_config()
        self.logger = get_logger("LabelLensPipeline")

        self.loader = DataLoader(target_column=self.config.target_column)
        self.profiler = DataProfiler()
        self.preprocessor = DataPreprocessor(scaling=self.config.ingestion.scaling)
        self.oof_estimator = OutOfFoldEstimator(
            n_splits=self.config.n_folds, random_state=self.config.random_state
        )
        self.signal_extractor = SignalExtractor(random_state=self.config.random_state)
        self.priority_engine = PriorityRankingEngine(
            weights=self.config.scoring.weights.model_dump()
        )
        self.version_manager = DatasetVersionManager()
        self.retrainer = DownstreamRetrainer(
            random_state=self.config.random_state, n_folds=self.config.n_folds
        )

    def run(self, df: pd.DataFrame, target_column: Optional[str] = None) -> Dict[str, Any]:
        """Execute complete 4-week pipeline end-to-end on input tabular dataset."""
        self.logger.info("Starting LabelLens Pipeline execution...")

        # Week 1: Data Ingestion & Preprocessing
        self.logger.info("[Week 1] Ingesting and profiling tabular dataset...")
        X_raw, y_raw = self.loader.split_features_target(df, target_column)
        profile_meta = self.profiler.profile(X_raw, y_raw)
        X_clean, y_clean = self.preprocessor.fit_transform(X_raw, y_raw)

        # Baseline Modeling & OOF
        self.logger.info("[Week 1] Computing Out-of-Fold predicted probabilities P(Y|X)...")
        oof_probs, all_oof = self.oof_estimator.compute_oof_probabilities(X_clean, y_clean)

        # Register initial version D_0
        self.version_manager.register_version("D_0", X_clean, y_clean, profile_meta)

        # Baseline performance
        base_eval = self.retrainer.evaluate_dataset(X_clean, y_clean)

        # Week 2: Detection Signal Extraction
        self.logger.info("[Week 2] Extracting Signals A, B, C, D...")
        signals_dict = self.signal_extractor.extract_all_signals(
            X=X_clean, y=y_clean, oof_probs=oof_probs, all_model_oof=all_oof
        )

        # Week 3: Prioritization & Ranking
        self.logger.info("[Week 3] Computing Benefit-Cost trade-offs and Top-K queue...")
        ranked_queue = self.priority_engine.rank_candidates(
            X=X_clean,
            y=y_clean,
            signals_dict=signals_dict,
            oof_probs=oof_probs,
            baseline_metrics=base_eval,
        )

        self.logger.info("Pipeline execution completed successfully.")
        return {
            "profile": profile_meta,
            "baseline_metrics": base_eval,
            "signals": signals_dict,
            "ranked_queue": ranked_queue,
            "version_manager": self.version_manager,
        }
