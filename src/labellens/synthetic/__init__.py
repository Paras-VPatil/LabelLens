"""
Benchmark Dataset Generator & Synthetic Noise Injections (Owner: Samruddhi).
Injects controlled label noise at 5%, 10%, and 20% with exact ground-truth error tracking.
"""

from labellens.synthetic.noise_generator import LabelNoiseInjector
from labellens.synthetic.benchmark_suites import BenchmarkSuiteGenerator

__all__ = ["LabelNoiseInjector", "BenchmarkSuiteGenerator"]
