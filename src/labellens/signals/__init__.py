"""
Detection Signals Module.
Extracts normalized signal score vectors S_i in [0, 1]^N across distinct analytical dimensions.
"""

from labellens.signals.base import BaseSignal
from labellens.signals.signal_utils import normalize_01, validate_signal_vector
from labellens.signals.signal_a_uncertainty import (
    UncertaintySignal,
    compute_uncertainty_signal,
)
from labellens.signals.neighborhood import (
    NeighborhoodDisagreementSignal,
    compute_neighborhood_disagreement,
    save_signal_b_artifacts,
)
from labellens.signals.signal_c_ensemble import (
    EnsembleDisagreementSignal,
    compute_disagreement_signal,
)
from labellens.signals.signal_d_outlierness import (
    OutliernessSignal,
    compute_outlierness_signal,
    save_signal_d_artifacts,
)
from labellens.signals.signal_e_conflict import ConflictingLabelSignal
from labellens.signals.signal_regression import RegressionSignalExtractor
from labellens.signals.signal_extractor import SignalExtractor

__all__ = [
    "BaseSignal",
    "normalize_01",
    "validate_signal_vector",
    "UncertaintySignal",
    "compute_uncertainty_signal",
    "NeighborhoodDisagreementSignal",
    "compute_neighborhood_disagreement",
    "save_signal_b_artifacts",
    "EnsembleDisagreementSignal",
    "compute_disagreement_signal",
    "OutliernessSignal",
    "compute_outlierness_signal",
    "save_signal_d_artifacts",
    "ConflictingLabelSignal",
    "RegressionSignalExtractor",
    "SignalExtractor",
]
