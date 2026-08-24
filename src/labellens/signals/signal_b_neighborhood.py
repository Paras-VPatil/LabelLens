"""
Signal B: Neighborhood Disagreement in Feature Space (TASK-005).
Re-exports components from labellens.signals.neighborhood.
"""

from labellens.signals.neighborhood import (
    NeighborhoodDisagreementSignal,
    compute_neighborhood_disagreement,
    save_signal_b_artifacts,
)

__all__ = [
    "NeighborhoodDisagreementSignal",
    "compute_neighborhood_disagreement",
    "save_signal_b_artifacts",
]
