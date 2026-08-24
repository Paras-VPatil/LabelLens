"""
Benchmark Dataset Generator & Synthetic Noise Injections (TASK-003).
"""

from labellens.synthetic.noise_generator import (
    LabelNoiseInjector,
    create_corrupted_benchmark,
)
from labellens.synthetic.benchmark_suites import (
    BenchmarkSuiteGenerator,
    save_benchmark_artifacts,
    generate_dataset_benchmarks,
)

__all__ = [
    "create_corrupted_benchmark",
    "save_benchmark_artifacts",
    "generate_dataset_benchmarks",
    "LabelNoiseInjector",
    "BenchmarkSuiteGenerator",
]
