"""Tests for real-noise human audit export and scoring scripts (T8)."""

import pandas as pd
import pytest

from scripts.export_audit_sample import export_audit_sample
from scripts.score_audit import score_audit_csv


def test_audit_export_leaves_verdicts_blank_and_scores_when_filled(tmp_path):
    out_csv = tmp_path / "audit_wine.csv"
    export_audit_sample(dataset="wine", top_k=20, output_path=str(out_csv))
    assert out_csv.exists()

    df = pd.read_csv(out_csv)
    assert len(df) == 20
    assert {"row_id", "features", "given_label", "predicted_label", "priority_score", "reviewer_verdict", "reviewer_notes"}.issubset(df.columns)
    assert df["reviewer_verdict"].isna().all()

    # Unfilled CSV must raise error rather than guessing
    with pytest.raises(ValueError):
        score_audit_csv(out_csv)

    # Simulate external audit verdicts on a temporary copy
    df["reviewer_verdict"] = df["reviewer_verdict"].astype(object)
    df.loc[:13, "reviewer_verdict"] = "error"
    df.loc[14:, "reviewer_verdict"] = "clean"
    filled_csv = tmp_path / "audit_wine_filled.csv"
    df.to_csv(filled_csv, index=False)

    summary = score_audit_csv(filled_csv)
    assert summary["scored_rows"] == 20
    assert summary["confirmed_errors"] == 14
    assert summary["flag_precision"] == 0.7
    assert summary["ci_95_low"] < 0.7 < summary["ci_95_high"]
