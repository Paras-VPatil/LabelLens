"""
Tests for Detection Signals (Signals A, B, C, D) and Signal Validation Engine.
"""

from labellens.baseline.oof_estimator import OutOfFoldEstimator
from labellens.signals.signal_extractor import SignalExtractor
from labellens.validation.signal_validator import SignalValidationEngine
from labellens.synthetic.noise_generator import LabelNoiseInjector


def test_signals_extraction_and_validation(clean_arrays):
    X, y_clean = clean_arrays

    # Inject 10% noise
    injector = LabelNoiseInjector(random_state=42)
    y_noisy, mask = injector.inject_uniform_noise(y_clean, noise_rate=0.10)

    # OOF baseline probabilities
    oof = OutOfFoldEstimator(n_splits=3, random_state=42)
    oof_probs, all_oof = oof.compute_oof_probabilities(X, y_noisy)

    # Signals
    extractor = SignalExtractor(random_state=42)
    signals = extractor.extract_all_signals(X, y_noisy, oof_probs, all_oof)

    assert "signal_a" in signals
    assert "signal_b" in signals
    assert "signal_c" in signals
    assert "signal_d" in signals

    for sig_name, scores in signals.items():
        assert len(scores) == len(y_noisy)
        assert scores.min() >= 0.0
        assert scores.max() <= 1.0

    # Validation
    validator = SignalValidationEngine()
    val_report = validator.evaluate_signals(signals, mask)
    assert not val_report.empty
    assert "roc_auc" in val_report.columns
