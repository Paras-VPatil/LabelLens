"""
Tests for Noise Injection and Benchmark Generation (Module - Samruddhi).
"""

from labellens.synthetic.noise_generator import LabelNoiseInjector
from labellens.synthetic.benchmark_suites import BenchmarkSuiteGenerator


def test_noise_injection(clean_arrays):
    _, y = clean_arrays
    injector = LabelNoiseInjector(random_state=42)
    y_noisy, mask = injector.inject_uniform_noise(y, noise_rate=0.10)

    assert len(y_noisy) == len(y)
    assert mask.sum() == int(len(y) * 0.10)
    assert (y_noisy[mask] != y[mask]).all()


def test_benchmark_suite_generation():
    gen = BenchmarkSuiteGenerator(random_state=42)
    suite = gen.generate_synthetic_suite(n_samples=100, noise_rates=[0.05, 0.10, 0.20])

    assert "5%" in suite["noise_levels"]
    assert "10%" in suite["noise_levels"]
    assert "20%" in suite["noise_levels"]
