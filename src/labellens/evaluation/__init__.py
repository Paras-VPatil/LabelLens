"""
Week 4: Downstream Retraining & Empirical Benchmark Proof.
Retrains downstream models on versioned datasets and generates comparative recovery curves.
"""

from labellens.evaluation.retrainer import DownstreamRetrainer
from labellens.evaluation.benchmark_proof import BenchmarkProofEngine
from labellens.evaluation.curves import RecoveryCurveVisualizer

__all__ = [
    "DownstreamRetrainer",
    "BenchmarkProofEngine",
    "RecoveryCurveVisualizer",
]
