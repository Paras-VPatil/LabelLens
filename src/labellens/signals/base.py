"""
Base interface for detection signals.
"""

from abc import ABC, abstractmethod
import numpy as np


from labellens.signals.signal_utils import normalize_01


class BaseSignal(ABC):
    """Abstract base class for all error detection signals."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Signal name identifier."""
        pass

    @abstractmethod
    def compute(self, **kwargs) -> np.ndarray:
        """Compute signal score vector S_i in [0, 1]^N.

        Higher scores indicate higher likelihood of label error / anomaly.
        """
        pass

    @staticmethod
    def min_max_normalize(scores: np.ndarray) -> np.ndarray:
        """Min-max normalize score vector into [0, 1] range."""
        return normalize_01(scores)
