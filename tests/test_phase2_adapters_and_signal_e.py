"""
Unit & Integration tests for Phase 2:
- T2.1 & T2.2: DataAdapter interface, multi-format ingestion (TSV, semicolon, JSON, JSONL)
- T2.6: Signal E (Duplicate & near-duplicate conflicting label detection)
- T2.9: Human-readable explanations per flagged record
"""

import io
import json
import pytest
import numpy as np
import pandas as pd

from labellens.data.adapters.base import BaseDataAdapter
from labellens.data.adapters.csv_adapter import CSVAdapter
from labellens.data.adapters.json_adapter import JSONAdapter
from labellens.data.adapters.registry import AdapterRegistry, registry
from labellens.signals.signal_e_conflict import ConflictingLabelSignal
from labellens.signals.signal_extractor import SignalExtractor
from backend.app.services.job_service import job_service
from backend.app.services.dataset_service import dataset_service


def test_tsv_and_semicolon_adapter(tmp_path):
    """T2.2: Verify CSVAdapter auto-detects TSV and semicolon-separated files."""
    adapter = CSVAdapter()

    # 1. TSV file
    tsv_path = tmp_path / "data.tsv"
    tsv_path.write_text("f1\tf2\ttarget\n1.0\t2.0\t0\n3.0\t4.0\t1\n", encoding="utf-8")
    df_tsv = adapter.load(tsv_path)
    assert df_tsv.shape == (2, 3)
    assert list(df_tsv.columns) == ["f1", "f2", "target"]

    # 2. Semicolon file
    semi_path = tmp_path / "data_semi.csv"
    semi_path.write_text("col_a;col_b;target\n10;20;0\n30;40;1\n", encoding="utf-8")
    df_semi = adapter.load(semi_path)
    assert df_semi.shape == (2, 3)
    assert list(df_semi.columns) == ["col_a", "col_b", "target"]


def test_json_and_jsonl_adapter(tmp_path):
    """T2.2: Verify JSONAdapter loads both standard JSON and JSONL records."""
    adapter = JSONAdapter()

    # 1. JSON Array
    json_path = tmp_path / "data.json"
    records = [{"x1": 1.2, "x2": 3.4, "label": 0}, {"x1": 5.6, "x2": 7.8, "label": 1}]
    json_path.write_text(json.dumps(records), encoding="utf-8")
    df_json = adapter.load(json_path)
    assert len(df_json) == 2
    assert "label" in df_json.columns

    # 2. JSONL / NDJSON
    jsonl_path = tmp_path / "data.jsonl"
    lines = "\n".join(json.dumps(r) for r in records) + "\n"
    jsonl_path.write_text(lines, encoding="utf-8")
    df_jsonl = adapter.load(jsonl_path)
    assert len(df_jsonl) == 2
    assert df_jsonl["x1"].iloc[0] == 1.2


def test_signal_e_conflicting_label_detection():
    """T2.6: Verify Signal E detects identical feature samples with contradictory labels."""
    signal_e = ConflictingLabelSignal()

    # Create dataset with 6 samples:
    # Samples 0 and 1 are EXACT duplicates in features, but have contradictory labels (0 vs 1)!
    # Samples 2 and 3 are exact duplicates with the SAME label (1 and 1) -> no conflict!
    # Samples 4 and 5 are distinct samples -> no conflict!
    X = np.array([
        [1.0, 2.0, 3.0],  # 0: conflicting duplicate
        [1.0, 2.0, 3.0],  # 1: conflicting duplicate
        [4.0, 5.0, 6.0],  # 2: consistent duplicate
        [4.0, 5.0, 6.0],  # 3: consistent duplicate
        [7.0, 8.0, 9.0],  # 4: distinct
        [9.0, 1.0, 2.0],  # 5: distinct
    ])
    y = np.array([0, 1, 1, 1, 0, 1])

    scores, explanations = signal_e.compute_with_explanations(X, y)

    # Samples 0 and 1 must receive high conflict scores
    assert scores[0] >= 0.9, f"Sample 0 conflict score was {scores[0]}"
    assert scores[1] >= 0.9, f"Sample 1 conflict score was {scores[1]}"

    # Explanations must identify the duplicate conflict peer
    assert explanations[0]["has_conflict"] is True
    assert explanations[0]["conflict_type"] == "exact"
    assert "Exact duplicate of sample #1" in explanations[0]["details"]

    assert explanations[1]["has_conflict"] is True
    assert "Exact duplicate of sample #0" in explanations[1]["details"]

    # Consistent duplicate samples (2, 3) and distinct samples (4, 5) must not receive conflict flags
    assert scores[4] == 0.0
    assert scores[5] == 0.0


def test_signal_extractor_integration():
    """T2.6: Verify SignalExtractor produces signal_e in extract_all_signals."""
    extractor = SignalExtractor(random_state=42)
    X = np.array([[1.0, 2.0], [1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    y = np.array([0, 1, 0, 1, 0])
    oof_probs = np.array([
        [0.8, 0.2],
        [0.3, 0.7],
        [0.9, 0.1],
        [0.1, 0.9],
        [0.8, 0.2],
    ])
    all_model_oof = {
        "rf": oof_probs,
        "lr": oof_probs,
    }

    signals = extractor.extract_all_signals(X, y, oof_probs, all_model_oof)
    assert "signal_a" in signals
    assert "signal_b" in signals
    assert "signal_c" in signals
    assert "signal_d" in signals
    assert "signal_e" in signals
    assert len(signals["signal_e"]) == 5
    assert signals["signal_e"][0] >= 0.5


def test_end_to_end_explanations_in_queue():
    """T2.9: Verify job pipeline enriches review queue with top_signal and human explanations."""
    job = job_service.create_job("ds-wine", run_in_background=False)
    assert job.status == "completed"

    res = job_service.get_job_status(job.id)
    assert res is not None

    from backend.app.services.storage import storage
    results = storage.get_results(job.result_id)
    assert results is not None

    queue = results["ranked_queue"]
    assert len(queue) > 0

    first_item = queue[0]
    assert "top_signal" in first_item
    assert "explanation" in first_item
    assert len(first_item["explanation"]) > 10

    # Verify signal_distribution includes Conflicting Duplicates (Signal E)
    sig_dist = {s["signal"]: s for s in results["signal_distribution"]}
    assert "Conflicting Duplicates" in sig_dist
    assert "Model Uncertainty" in sig_dist

