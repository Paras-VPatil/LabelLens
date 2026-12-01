"""
Unit tests for DataCompatibilityValidator (missing labels, CV folds, high cardinality, detectability).
"""

import numpy as np
import pandas as pd

from labellens.validation.data_compatibility import DataCompatibilityValidator


def test_missing_and_variant_labels_dropped_with_count():
    df_X = pd.DataFrame({
        "f1": np.linspace(0, 10, 30),
        "f2": np.linspace(10, 0, 30),
    })
    labels = ["cat"] * 12 + ["dog"] * 13 + ["", "nan", "?", None, "unknown"]
    y = pd.Series(labels)

    validator = DataCompatibilityValidator(target_cv_splits=5)
    report = validator.validate(df_X, y)

    assert report.is_compatible is True
    assert report.n_rows_input == 30
    assert report.n_rows_valid == 25
    assert report.dropped_missing_labels == 5
    assert report.n_classes == 2
    assert report.recommended_cv_splits == 5
    assert len(report.warnings) >= 1


def test_cv_folds_auto_reduced_for_small_minority_class():
    df_X = pd.DataFrame({
        "f1": np.arange(30, dtype=float),
        "f2": np.arange(30, dtype=float) * 2.0,
    })
    y = pd.Series([0] * 27 + [1] * 3)

    validator = DataCompatibilityValidator(target_cv_splits=5)
    report = validator.validate(df_X, y)

    assert report.is_compatible is True
    assert report.min_class_count == 3
    assert report.recommended_cv_splits == 3
    assert any("reducing CV folds" in w for w in report.warnings)


def test_detectability_check_distinguishes_signal_vs_noise():
    rng = np.random.default_rng(42)
    X_noise = rng.normal(size=(120, 8))
    y_rand = rng.integers(0, 2, size=120)

    res_noise = DataCompatibilityValidator.check_label_detectability(X_noise, y_rand)
    assert res_noise["accuracy_lift"] < 0.08

    X_sig = np.vstack([
        rng.normal(loc=-2.0, scale=0.5, size=(60, 4)),
        rng.normal(loc=+2.0, scale=0.5, size=(60, 4)),
    ])
    y_sig = np.array([0] * 60 + [1] * 60)
    res_sig = DataCompatibilityValidator.check_label_detectability(X_sig, y_sig)
    assert res_sig["is_detectable"] is True
    assert res_sig["oof_accuracy"] > 0.90
