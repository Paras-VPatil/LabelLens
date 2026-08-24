"""
Uncertainty signal module alias (Owner: Paras - TASK-003).
Redirects to labellens.signals.signal_a_uncertainty.
"""

from labellens.signals.signal_a_uncertainty import (
    UncertaintySignal,
    compute_uncertainty_signal,
)

__all__ = [
    "UncertaintySignal",
    "compute_uncertainty_signal",
]
