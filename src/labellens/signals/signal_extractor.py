"""
Signal Extractor Coordinator.
Extracts and packages detection signals (A, B, C, D, E) into a unified dictionary of S_i in [0, 1]^N arrays
for both classification and continuous regression tasks.
"""

from typing import Dict, Any, Tuple, List, Optional
import numpy as np
import pandas as pd
from labellens.signals.signal_a_uncertainty import UncertaintySignal
from labellens.signals.signal_b_neighborhood import NeighborhoodDisagreementSignal
from labellens.signals.signal_c_ensemble import EnsembleDisagreementSignal
from labellens.signals.signal_d_outlierness import OutliernessSignal
from labellens.signals.signal_e_conflict import ConflictingLabelSignal
from labellens.signals.signal_regression import RegressionSignalExtractor


class SignalExtractor:
    """Coordinates extraction of error detection signals A, B, C, D, and E."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.signal_a = UncertaintySignal()
        self.signal_b = NeighborhoodDisagreementSignal()
        self.signal_c = EnsembleDisagreementSignal()
        self.signal_d = OutliernessSignal(random_state=random_state)
        self.signal_e = ConflictingLabelSignal()
        self.latest_conflict_explanations: List[Dict[str, Any]] = []
        self.latest_regression_explanations: List[Dict[str, Any]] = []

    def extract_all_signals(
        self,
        X: np.ndarray,
        y: np.ndarray,
        oof_probs: np.ndarray,
        all_model_oof: Dict[str, np.ndarray],
        task_type: str = "classification",
    ) -> Dict[str, np.ndarray]:
        """Extract standardized arrays S_i in [0, 1]^N for all detection signals.

        Returns:
            Dict containing 'signal_a', 'signal_b', 'signal_c', 'signal_d', 'signal_e'.
        """
        if task_type == "regression":
            reg_ext = RegressionSignalExtractor(random_state=self.random_state)
            signals = reg_ext.extract_all_signals(
                X=X,
                y=y,
                oof_preds=oof_probs.ravel() if isinstance(oof_probs, np.ndarray) else np.asarray(oof_probs).ravel(),
                all_model_oof=all_model_oof
            )
            self.latest_regression_explanations = reg_ext.latest_explanations
            return signals

        s_a = self.signal_a.compute(probs=oof_probs, y=y)
        s_b = self.signal_b.compute(X=X, y=y)
        s_c = self.signal_c.compute(all_model_oof=all_model_oof, y=y)
        s_d = self.signal_d.compute(X=X)
        s_e, explanations = self.signal_e.compute_with_explanations(X=X, y=y)
        self.latest_conflict_explanations = explanations

        return {
            "signal_a": s_a,
            "signal_b": s_b,
            "signal_c": s_c,
            "signal_d": s_d,
            "signal_e": s_e,
        }

    def to_dataframe(self, signals_dict: Dict[str, np.ndarray]) -> pd.DataFrame:
        """Convert signal array dictionary into a structured pandas DataFrame."""
        return pd.DataFrame(signals_dict)
