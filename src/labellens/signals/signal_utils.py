"""
Signal processing and normalization utilities (Owner: Paras - TASK-003).
"""

from typing import Optional
import numpy as np


def normalize_01(scores: np.ndarray) -> np.ndarray:
    """Safely min-max normalize a 1D score vector into [0, 1].
    
    Handles constant vectors, floating-point edge cases, and guarantees output in [0, 1].
    """
    arr = np.asarray(scores, dtype=np.float64)
    if arr.size == 0:
        return arr

    if np.isnan(arr).any() or np.isinf(arr).any():
        raise ValueError("Cannot normalize score array containing NaN or Infinite values.")

    s_min = float(np.min(arr))
    s_max = float(np.max(arr))

    if np.isclose(s_max, s_min, atol=1e-12):
        return np.zeros_like(arr, dtype=np.float64)

    normalized = (arr - s_min) / (s_max - s_min)
    return np.clip(normalized, 0.0, 1.0)


def validate_signal_vector(signal: np.ndarray, n_samples: int, name: str = "signal") -> None:
    """Validate that a signal vector matches shape, finiteness, and [0, 1] range bounds."""
    if not isinstance(signal, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray for {name}, got {type(signal)}")

    if signal.shape != (n_samples,):
        raise ValueError(f"Shape mismatch for {name}: expected ({n_samples},), got {signal.shape}")

    if np.isnan(signal).any():
        raise ValueError(f"{name} contains NaN values.")

    if np.isinf(signal).any():
        raise ValueError(f"{name} contains Infinite values.")

    if not np.all(signal >= -1e-9) or not np.all(signal <= 1.0 + 1e-9):
        raise ValueError(f"{name} out of valid range [0, 1]: min={signal.min()}, max={signal.max()}")
