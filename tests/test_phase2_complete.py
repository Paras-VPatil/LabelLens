"""
Comprehensive Test Suite for Phase 2 Tabular Completeness and Scale.
Verifies:
- T2.4: Smarter Preprocessing (Constant cols, ID cols, Date features, High-cardinality, TF-IDF text)
- T2.5: Probability Calibration, Balanced Class Weights, LightGBM
- T2.7: Continuous Regression Tasks and Regression Detection Signals
- T2.2: SQLite DataAdapter round-trip
- T3.2: Text Modality DataAdapter round-trip
"""

import tempfile
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from labellens.ingestion.preprocessor import DataPreprocessor
from labellens.modeling.models import (
    build_logistic_regression,
    build_random_forest,
    build_lightgbm,
    build_ridge,
    build_random_forest_regressor,
    get_baseline_regressors,
)
from labellens.modeling.oof import OutOfFoldEstimator
from labellens.signals.signal_regression import RegressionSignalExtractor
from labellens.prioritization.priority_engine import PriorityRankingEngine
from labellens.data.adapters.sqlite_adapter import SQLiteAdapter
from labellens.data.adapters.text_adapter import TextAdapter
from labellens.data.adapters.registry import registry


class TestSmartPreprocessing:
    """Tests for T2.4 Smarter Preprocessing capabilities."""

    def test_preprocessor_removes_constant_and_id_columns(self):
        df = pd.DataFrame({
            "record_id": [f"rec_{i:04d}" for i in range(60)],
            "zero_variance": [999.0] * 60,
            "feature_num": np.linspace(1, 10, 60),
            "feature_cat": ["A", "B", "C"] * 20,
            "target": [0, 1] * 30,
        })
        prep = DataPreprocessor(drop_constant_cols=True, drop_id_cols=True)
        X_clean, y_clean = prep.fit_transform(df.drop(columns=["target"]), df["target"])

        assert "zero_variance" in prep.dropped_constant_cols
        assert "record_id" in prep.dropped_id_cols
        assert len(prep.dropped_constant_cols) == 1
        assert len(prep.dropped_id_cols) == 1
        assert X_clean.shape[0] == 60

    def test_preprocessor_extracts_date_features(self):
        df = pd.DataFrame({
            "event_date": ["2024-01-15", "2024-06-20", "2024-11-05"] * 20,
            "amount": np.random.uniform(10, 100, 60),
            "target": [0, 1] * 30,
        })
        prep = DataPreprocessor(extract_date_features=True)
        X_clean, y_clean = prep.fit_transform(df.drop(columns=["target"]), df["target"])

        assert "event_date" in prep.date_cols
        feature_names = prep.feature_names
        assert any("event_date__year" in f for f in feature_names)
        assert any("event_date__month" in f for f in feature_names)
        assert any("event_date__day" in f for f in feature_names)

    def test_preprocessor_caps_high_cardinality_categories(self):
        # 40 unique categories in a 100-row dataset
        df = pd.DataFrame({
            "city": [f"City_{i}" for i in range(40)] + ["City_0"] * 60,
            "val": np.random.randn(100),
            "target": [0, 1] * 50,
        })
        prep = DataPreprocessor(max_categorical_cardinality=10)
        X_clean, y_clean = prep.fit_transform(df.drop(columns=["target"]), df["target"])

        # Top 9 categories + 1 __other__ = max 10 categorical columns
        assert "city" in prep.top_categories_map
        assert len(prep.top_categories_map["city"]) == 9
        # Total columns should be small (1 numeric + at most 10 one-hot)
        assert X_clean.shape[1] <= 12

    def test_preprocessor_handles_free_text_via_tfidf(self):
        df = pd.DataFrame({
            "review_notes": [
                "product arrived broken customer demands full immediate refund",
                "excellent high quality packaging prompt expedited delivery on time",
                "wrong color item sent returning package immediately thank you",
            ] * 20,
            "rating": [1, 5, 2] * 20,
            "target": [0, 1, 0] * 20,
        })
        prep = DataPreprocessor(handle_text_columns=True, max_text_features=15)
        X_clean, y_clean = prep.fit_transform(df.drop(columns=["target"]), df["target"])

        assert "review_notes" in prep.text_cols
        assert "review_notes" in prep.text_vectorizers
        assert any("tfidf" in f for f in prep.feature_names)


class TestProbabilityCalibrationAndModels:
    """Tests for T2.5 Calibration, Class Imbalance, and LightGBM."""

    def test_lightgbm_classifier(self):
        X = np.random.randn(60, 4)
        y = np.array([0] * 40 + [1] * 20)  # Imbalanced
        clf = build_lightgbm(random_state=42, n_estimators=10)
        clf.fit(X, y)
        probs = clf.predict_proba(X)
        assert probs.shape == (60, 2)
        assert np.allclose(probs.sum(axis=1), 1.0)

    def test_calibrated_oof_estimator(self):
        X = np.random.randn(80, 5)
        y = np.random.choice([0, 1], size=80)
        oof_est = OutOfFoldEstimator(n_splits=3, random_state=42, calibrate=True)
        res = oof_est.fit_predict(X, y)

        assert "oof_probs" in res
        probs = res["oof_probs"]
        assert probs.shape == (80, 2)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
        assert res["metrics"]["ensemble"]["accuracy"] >= 0.0


class TestContinuousRegressionSupport:
    """Tests for T2.7 Regression tasks and detection signals."""

    def test_regression_oof_estimator(self):
        np.random.seed(42)
        X = np.random.randn(60, 4)
        # Linear relationship + noise
        y = 2.5 * X[:, 0] - 1.2 * X[:, 1] + np.random.normal(0, 0.2, 60)

        oof_est = OutOfFoldEstimator(n_splits=3, random_state=42, task_type="regression")
        res = oof_est.fit_predict(X, y)

        assert res["task_type"] == "regression"
        oof_preds = res["oof_preds"]
        assert oof_preds.shape == (60,)
        metrics = res["metrics"]["ensemble"]
        assert "mae" in metrics
        assert "rmse" in metrics
        assert "r2" in metrics
        assert metrics["r2"] > 0.5  # Strong regression fit

    def test_regression_signals_extractor(self):
        np.random.seed(42)
        X = np.random.randn(50, 3)
        y = 3.0 * X[:, 0] + np.random.normal(0, 0.1, 50)
        # Inject one severe label outlier at index 0
        y[0] += 50.0

        oof_preds = 3.0 * X[:, 0]
        all_model_oof = {
            "ridge": oof_preds + 0.05,
            "rf": oof_preds - 0.05,
            "xgb": oof_preds + 0.02,
        }

        extractor = RegressionSignalExtractor(n_neighbors=5, random_state=42)
        signals = extractor.extract_all_signals(X, y, oof_preds, all_model_oof)

        assert "signal_a" in signals
        assert "signal_b" in signals
        assert "signal_c" in signals
        assert "signal_d" in signals
        assert "signal_e" in signals

        # Sample 0 has massive residual, should score near 1.0 in signal_a
        assert signals["signal_a"][0] >= 0.95
        assert len(extractor.latest_explanations) == 50
        assert "residual" in extractor.latest_explanations[0]["explanation"].lower() or "observed" in extractor.latest_explanations[0]["explanation"].lower()

    def test_regression_priority_ranking(self):
        np.random.seed(42)
        X = np.random.randn(40, 2)
        y = 5.0 * X[:, 0]
        y[5] += 100.0  # Massive label error

        oof_preds = 5.0 * X[:, 0]
        all_model_oof = {"ridge": oof_preds, "rf": oof_preds, "xgb": oof_preds}

        extractor = RegressionSignalExtractor(random_state=42)
        signals = extractor.extract_all_signals(X, y, oof_preds, all_model_oof)

        engine = PriorityRankingEngine()
        ranked = engine.rank_candidates(
            X=X,
            y=y,
            signals_dict=signals,
            oof_probs=oof_preds[:, np.newaxis],
            baseline_metrics={"mae": 1.5, "rmse": 2.0},
        )
        assert len(ranked) == 40
        # The corrupted sample 5 should be ranked first or among the top 3
        top_candidates = ranked.head(3)["sample_index"].tolist()
        assert 5 in top_candidates


class TestAdaptersSQLiteAndText:
    """Tests for SQLiteAdapter and TextAdapter."""

    def test_sqlite_adapter_round_trip(self, tmp_path):
        db_path = tmp_path / "test_data.db"
        # Create a sample SQLite database
        conn = sqlite3.connect(db_path)
        df_orig = pd.DataFrame({
            "age": [25, 30, 45, 50],
            "salary": [50000.0, 70000.0, 95000.0, 110000.0],
            "purchased": [0, 1, 1, 0]
        })
        df_orig.to_sql("customers", conn, index=False)
        conn.close()

        adapter = SQLiteAdapter()
        assert adapter.detect(db_path) is True

        # Load
        df_loaded = adapter.load(db_path)
        assert len(df_loaded) == 4
        assert list(df_loaded.columns) == ["age", "salary", "purchased"]

        # Export
        out_db = tmp_path / "exported.db"
        adapter.export(df_loaded, out_db, table_name="customers_cleaned")
        assert out_db.exists()

        df_check = adapter.load(out_db, table_name="customers_cleaned")
        assert len(df_check) == 4

    def test_text_adapter_load_and_embeddings(self, tmp_path):
        txt_path = tmp_path / "corpus.txt"
        corpus = [
            "This movie was fantastic and brilliant\tpositive",
            "Terrible film complete waste of time\tnegative",
            "An absolute masterpiece of modern cinema\tpositive",
            "Boring slow and completely predictable\tnegative",
        ]
        txt_path.write_text("\n".join(corpus), encoding="utf-8")

        adapter = TextAdapter()
        assert adapter.detect(txt_path) is True

        df = adapter.load(txt_path)
        assert len(df) == 4
        assert "text" in df.columns
        assert "label" in df.columns

        # Embeddings
        feat_df = adapter.to_embeddings(df, text_column="text", max_features=5)
        assert feat_df.shape[0] == 4
        assert any(col.startswith("tfidf_") for col in feat_df.columns)

