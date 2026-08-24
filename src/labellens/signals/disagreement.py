"""
Disagreement signal module alias (Owner: Paras - TASK-003).
Redirects to labellens.signals.signal_c_ensemble.
"""

from labellens.signals.signal_c_ensemble import (
    EnsembleDisagreementSignal,
    compute_disagreement_signal,
)

__all__ = [
    "EnsembleDisagreementSignal",
    "compute_disagreement_signal",
]
