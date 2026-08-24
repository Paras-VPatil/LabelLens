"""
Manual Benchmark & Demonstration Script for TASK 3.1: Expected Correction Benefit Model.
Evaluates Breast Cancer (569), Wine (178), and Adult (32561).
"""

import sys
from pathlib import Path

# Add src to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from labellens.ingestion.loader import DataLoader
from labellens.ingestion.preprocessor import DataPreprocessor
from labellens.baseline.oof_estimator import OutOfFoldEstimator
from labellens.signals.signal_extractor import SignalExtractor
from labellens.prioritization.benefit_model import ExpectedBenefitModel


def run_benchmark():
    loader = DataLoader()
    model = ExpectedBenefitModel()

    datasets = [
        ("Breast Cancer", "breast_cancer", "target", True),
        ("Wine", "wine", "target", True),
        ("Adult", "adult", "income", False),  # Full scale test with mock signals/oof for speed
    ]

    print("\n" + "=" * 52)
    print("EXPECTED CORRECTION BENEFIT - BENCHMARK VERIFICATION")
    print("=" * 52)

    for name, key, target_col, run_full_oof in datasets:
        print(f"\nDataset: {name}")
        df = loader.load_builtin_dataset(key)
        X_raw, y_raw = loader.split_features_target(df, target_column=target_col)
        preprocessor = DataPreprocessor(scaling="standard")
        X, y = preprocessor.fit_transform(X_raw, y_raw)

        n_samples = len(y)
        n_features = X.shape[1]
        print(f"Samples: {n_samples}, Features: {n_features}")

        if run_full_oof:
            oof = OutOfFoldEstimator(n_splits=3, random_state=42)
            oof_probs, all_oof = oof.compute_oof_probabilities(X, y)
            extractor = SignalExtractor(random_state=42)
            signals = extractor.extract_all_signals(X, y, oof_probs, all_oof)
        else:
            # For Adult (32,561 samples), test feature matrix and sample importance scaling
            oof_probs = np.full((n_samples, 2), 0.5)
            # simulate 10% high loss samples
            np.random.seed(42)
            oof_probs[np.arange(n_samples), y] = np.random.uniform(0.1, 0.99, n_samples)
            signals = {
                "signal_a": np.random.uniform(0.0, 1.0, n_samples),
                "signal_b": np.random.uniform(0.0, 1.0, n_samples),
                "signal_c": np.random.uniform(0.0, 1.0, n_samples),
                "signal_d": np.random.uniform(0.0, 1.0, n_samples),
            }

        p_wrong = model.estimate_p_wrong(signals_dict=signals)
        impact = model.estimate_sample_importance(y=y, oof_probs=oof_probs, X=X)
        benefit = model.compute_expected_benefit(
            X=X, y=y, oof_probs=oof_probs, signals_dict=signals
        )

        print("\nP_wrong:")
        print(f"  Min:  {p_wrong.min():.4f}")
        print(f"  Max:  {p_wrong.max():.4f}")
        print(f"  Mean: {p_wrong.mean():.4f}")

        print("\nImpact:")
        print(f"  Min:  {impact.min():.4f}")
        print(f"  Max:  {impact.max():.4f}")
        print(f"  Mean: {impact.mean():.4f}")

        print("\nBenefit:")
        print(f"  Shape:    {benefit.shape}")
        print(f"  Min:      {benefit.min():.4f}")
        print(f"  Max:      {benefit.max():.4f}")
        print(f"  Mean:     {benefit.mean():.4f}")
        print(f"  NaN:      {np.isnan(benefit).sum()}")
        print(f"  Inf:      {np.isinf(benefit).sum()}")
        print(f"  Range:    [{benefit.min():.4f}, {benefit.max():.4f}] in [0, 1]")

        is_valid = (
            benefit.shape == (n_samples,)
            and not np.isnan(benefit).any()
            and not np.isinf(benefit).any()
            and (benefit >= 0.0).all()
            and (benefit <= 1.0).all()
        )
        print(f"  Contract: {'PASS' if is_valid else 'FAIL'}")
        print("-" * 52)


if __name__ == "__main__":
    run_benchmark()
