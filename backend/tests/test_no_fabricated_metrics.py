"""
Backend truth tests verifying zero fabricated constants or F1-aliased AUC-ROC metrics (T7).
"""

import pytest
from backend.app.services.job_service import job_service
from backend.app.api.jobs import apply_correction, get_job_benchmark, get_job_results
from backend.app.schemas.job import CorrectionApplyRequest
from backend.app.services.storage import storage


def test_metrics_vary_across_datasets_and_auc_differs_from_f1():
    """Verify results and benchmark metrics are computed dynamically from dataset arrays."""
    job_bc = job_service.create_job(
        dataset_id="ds-breast-cancer",
        config={"n_folds": 2, "random_state": 42},
        run_in_background=False,
    )
    job_wine = job_service.create_job(
        dataset_id="ds-wine",
        config={"n_folds": 2, "random_state": 42},
        run_in_background=False,
    )

    res_bc = get_job_results(job_bc.id)
    res_wine = get_job_results(job_wine.id)

    # Metrics must differ genuinely across datasets
    assert res_bc["summary"]["estimated_noise_rate"] != res_wine["summary"]["estimated_noise_rate"]
    assert res_bc["summary"]["estimated_correction_impact"] != res_wine["summary"]["estimated_correction_impact"]
    assert "estimated_noise_rate_ci" in res_bc["summary"]
    lo, hi = res_bc["summary"]["estimated_noise_rate_ci"]
    assert 0.0 <= lo <= res_bc["summary"]["estimated_noise_rate"] <= hi <= 1.0

    # Before corrections, budget_curves must be empty (not fake 0/5/10/15/20 placeholders)
    bench_before = get_job_benchmark(job_wine.id)
    assert bench_before["has_corrections"] is False
    assert bench_before["budget_curves"] == []

    # Apply real corrections from queue and verify empirical retraining + genuine AUC-ROC
    q = res_wine["ranked_queue"]
    for cand in q[:4]:
        apply_correction(
            job_wine.id,
            cand["id"],
            CorrectionApplyRequest(
                new_label=str(cand["predicted_label"]),
                original_label=str(cand["observed_label"]),
                reviewer_id="test_expert",
                reason="truth check",
            ),
        )

    bench_after = get_job_benchmark(job_wine.id)
    assert bench_after["has_corrections"] is True
    assert bench_after["is_computed"] is True
    assert len(bench_after["budget_curves"]) == 5

    # Genuine AUC-ROC must be computed independently and differ from F1 Macro
    b_auc = bench_after["before"].get("auc_roc")
    b_f1 = bench_after["before"].get("f1_macro")
    assert b_auc is not None
    assert b_auc != b_f1
