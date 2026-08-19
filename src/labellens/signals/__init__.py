"""
Week 2: Detection Signals Module.
Extracts normalized signal score vectors S_i in [0, 1]^N across 4 distinct analytical dimensions.
"""

from labellens.signals.base import BaseSignal
from labellens.signals.signal_a_uncertainty import UncertaintySignal
from labellens.signals.signal_b_neighborhood import NeighborhoodDisagreementSignal
from labellens.signals.signal_c_ensemble import EnsembleDisagreementSignal
from labellens.signals.signal_d_outlierness import OutliernessSignal
from labellens.signals.signal_extractor import SignalExtractor

__all__ = [
    "BaseSignal",
    "UncertaintySignal",
    "NeighborhoodDisagreementSignal",
    "EnsembleDisagreementSignal",
    "OutliernessSignal",
    "SignalExtractor",
]
