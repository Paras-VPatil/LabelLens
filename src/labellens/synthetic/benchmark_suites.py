"""
Benchmark Suite Generator for curating clean public datasets and generating multi-noise level suites.
"""

from typing import Dict, List, Any
import numpy as np
from sklearn.datasets import make_classification, load_breast_cancer, load_wine
from labellens.synthetic.noise_generator import LabelNoiseInjector


class BenchmarkSuiteGenerator:
    """Generates standardized benchmark testbeds with 5%, 10%, 20% label noise."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.injector = LabelNoiseInjector(random_state=random_state)

    def generate_synthetic_suite(
        self,
        n_samples: int = 1500,
        n_features: int = 20,
        n_classes: int = 2,
        noise_rates: List[float] = [0.05, 0.10, 0.20],
    ) -> Dict[str, Any]:
        """Create a synthetic dataset benchmark suite across multiple noise levels."""
        X, y_clean = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=int(n_features * 0.75),
            n_classes=n_classes,
            random_state=self.random_state,
        )

        suite = {
            "name": "synthetic_benchmark",
            "X": X,
            "y_clean": y_clean,
            "noise_levels": {},
        }

        for rate in noise_rates:
            y_noisy, mask = self.injector.inject_uniform_noise(y_clean, noise_rate=rate)
            suite["noise_levels"][f"{int(rate * 100)}%"] = {
                "noise_rate": rate,
                "y_noisy": y_noisy,
                "noise_mask": mask,
                "n_corrupted": int(mask.sum()),
            }

        return suite
