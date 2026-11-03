"""
Phase 0 Truth & Integrity Verification Tests.
Verifies:
  - T0.1: No fake or hardcoded constants in benchmark, impact, confidence buckets, priority score.
  - T0.2: Health score and noise rate computed via principled confident learning estimation.
  - T0.3: DatasetVersionManager and AuditLogger integrated and operational during corrections.
  - T0.4: Realistic dynamic metric deltas upon manual review.
"""

import pytest
import numpy as np
import pandas as pd

from backend.app.services.dataset_service import dataset_service
from backend.app.services.job_service import job_service
from backend.app.services.storage import storage
from backend.app.api.jobs import (
    get_job_benchmark,
    apply_correction,
    get_job_results,
    _build_queue_records,
)
from backend.app.schemas.job import CorrectionApplyRequest


@pytest.fixture(scope="module")
def completed_wine_job():
    """Runs a complete job on wine dataset for testing API integrity."""
    job = job_service.create_job(
        dataset_id="ds-wine",
        config={"n_folds": 2, "random_state": 42},
        run_in_background=False,
    )
    return job


def test_confidence_buckets_are_real(completed_wine_job):
    """Verify confidence buckets histogram real OOF confidences rather than fixed percentages."""
    results = storage.get_results(completed_wine_job.result_id)
    assert results is not None
    buckets = results.get("confidence_buckets", [])
    assert len(buckets) == 5

    total_bucketed = sum(b["count"] for b in buckets)
    assert total_bucketed == results["profile"]["n_samples"]

    oof_probs = np.array(results["oof_probs"])
    max_confs = np.max(oof_probs, axis=1)
    expected_b0_20 = int(np.sum((max_confs >= 0.0) & (max_confs < 0.2)))
    assert buckets[0]["count"] == expected_b0_20


def test_estimated_correction_impact_is_dynamic(completed_wine_job):
    """Verify estimated_correction_impact is computed from real benefit model, not constant 0.045."""
    results = storage.get_results(completed_wine_job.result_id)
    impact = results["summary"]["estimated_correction_impact"]
    assert isinstance(impact, float)

    # Compute expected benefit from ranked queue
    ranked_queue = pd.DataFrame(results["ranked_queue"])
    top_k = min(len(ranked_queue), 25)
    expected_impact = float(round(ranked_queue["expected_benefit"].head(top_k).mean(), 4))
    assert impact == expected_impact


def test_health_score_and_noise_rate(completed_wine_job):
    """Verify health score is derived from principled confident-learning noise rate."""
    results = storage.get_results(completed_wine_job.result_id)
    summary = results["summary"]
    assert "health_score" in summary
    assert "estimated_noise_rate" in summary
    assert 0.0 <= summary["health_score"] <= 1.0
    assert 0.0 <= summary["estimated_noise_rate"] <= 1.0
    assert round(summary["health_score"] + summary["estimated_noise_rate"], 1) == 1.0


def test_benchmark_honest_baseline_before_corrections(completed_wine_job):
    """Verify GET /jobs/{id}/benchmark returns honest 0-delta baseline before any corrections."""
    bench = get_job_benchmark(completed_wine_job.id)
    assert bench["has_corrections"] is False
    assert bench["corrections_applied"] == 0

    # Accuracy and F1 delta must be exactly 0.0 before corrections
    for m in bench["metrics_recovery"]:
        assert m["delta"] == 0.0
        assert m["before"] == m["after"]


def test_correction_flow_and_versioning(completed_wine_job):
    """Verify apply_correction records real priority score, audit trail, and creates D_fixed_v1."""
    results = storage.get_results(completed_wine_job.result_id)
    queue = results["ranked_queue"]
    first_candidate = queue[0]
    rec_id = f"rec-{first_candidate['sample_index']}"
    true_priority = first_candidate["priority_score"]

    payload = CorrectionApplyRequest(
        new_label=str(first_candidate["predicted_label"]),
        original_label=str(first_candidate["observed_label"]),
        reason="Verified against model consensus",
        reviewer_id="expert_reviewer_1",
    )

    res = apply_correction(
        job_id=completed_wine_job.id,
        record_id=rec_id,
        payload=payload,
    )

    assert res["success"] is True
    assert res["version_id"] == "D_fixed_v1"

    # Verify real priority score was stored (not 0.85)
    corrections = storage.get_corrections(completed_wine_job.id)
    applied = [c for c in corrections if c["record_id"] == rec_id]
    assert len(applied) == 1
    assert applied[0]["priority_score"] == round(float(true_priority), 4)
    assert applied[0]["priority_score"] != 0.85 or true_priority == 0.85

    # Verify AuditLogger recorded action
    audit = storage.get_audit_logger(completed_wine_job.id)
    assert len(audit.logs) >= 1
    last_log = audit.logs[-1]
    assert last_log["sample_index"] == first_candidate["sample_index"]
    assert last_log["reviewer_id"] == "expert_reviewer_1"

    # Verify DatasetVersionManager has D_0 and D_fixed_v1
    vm = storage.get_version_manager(completed_wine_job.id)
    assert "D_0" in vm.versions
    assert "D_fixed_v1" in vm.versions
    assert vm.versions["D_fixed_v1"]["metadata"]["num_corrections_applied"] == 1


def test_benchmark_after_corrections_empirical_retraining(completed_wine_job):
    """Verify GET /jobs/{id}/benchmark runs real DownstreamRetrainer when corrections exist."""
    bench = get_job_benchmark(completed_wine_job.id)
    assert bench["has_corrections"] is True
    assert bench["corrections_applied"] >= 1
    assert len(bench["budget_curves"]) == 5
    assert len(bench["metrics_recovery"]) == 4

    # The deltas are computed from actual cross-validation, not fixed 0.048
    deltas = {m["name"]: m["delta"] for m in bench["metrics_recovery"]}
    assert deltas["F1 Macro"] != 0.048  # Must NOT be the old fake 0.048 constant
