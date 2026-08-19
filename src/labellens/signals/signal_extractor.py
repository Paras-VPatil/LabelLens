"""
Signal Extractor Coordinator.
Extracts and packages all four detection signals into a unified dictionary of S_i in [0, 1]^N arrays.
"""

from typing import Dict, Any
import numpy as np
import pandas as pd
from labellens.signals.signal_a_uncertainty import UncertaintySignal
from labellens.signals.signal_b_neighborhood import NeighborhoodDisagreementSignal
from labellens.signals.signal_c_ensemble import EnsembleDisagreementSignal
from labellens.signals.signal_d_outlierness import OutliernessSignal


class SignalExtractor:
    """Coordinates extraction of all 4 detection signals."""

    def __init__(self, random_state: int = 42):
        self.signal_a = UncertaintySignal()
        self.signal_b = NeighborhoodDisagreementSignal()
        self.signal_c = EnsembleDisagreementSignal()
        self.signal_d = OutliernessSignal(random_state=random_state)

    def extract_all_signals(
        self,
        X: np.ndarray,
        y: np.ndarray,
        oof_probs: np.ndarray,
        all_model_oof: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        """Extract standardized arrays S_i in [0, 1]^N for all 4 detection signals.

        Returns:
            Dict containing 'signal_a', 'signal_b', 'signal_c', 'signal_d'.
        """
        s_a = self.signal_a.compute(probs=oof_probs, y=y)
        s_b = self.signal_b.compute(X=X, y=y)
        s_c = self.signal_c.compute(all_model_oof=all_model_oof, y=y)
        s_d = self.signal_d.compute(X=X)

        return {
            "signal_a": s_a,
            "signal_b": s_b,
            "signal_c": s_c,
            "signal_d": s_d,
        }

    def to_dataframe(self, signals_dict: Dict[str, np.ndarray]) -> pd.DataFrame:
        """Convert signal array dictionary into a structured pandas DataFrame."""
        return pd.DataFrame(signals_dict)
