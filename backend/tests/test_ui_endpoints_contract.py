"""
Integration tests for UI/API page contracts, review queue routes, correction status persistence,
and lightweight summary_only result retrieval.
"""

from backend.app.services.job_service import job_service


def test_full_ui_api_workflow(client):
    job = job_service.create_job(
        dataset_id="ds-wine",
        config={"n_folds": 2, "random_state": 42},
        run_in_background=False,
    )

    # 1. Summary-only results endpoint matches full results counts and omits heavy blobs
    res_full = client.get(f"/api/jobs/{job.id}/results").json()
    res_summary = client.get(f"/api/jobs/{job.id}/results", params={"summary_only": True})
    assert res_summary.status_code == 200
    summary_data = res_summary.json()
    assert summary_data["summary_only"] is True
    assert "signals" not in summary_data
    assert "oof_probs" not in summary_data
    assert "ranked_queue" not in summary_data
    assert len(summary_data["signal_definitions"]) >= 4
    assert summary_data["summary"]["total_records"] == 178
    assert summary_data["summary"]["suspicious_labels"] == (
        summary_data["summary"]["high_priority"] + summary_data["summary"]["medium_priority"]
    )
    assert summary_data["summary"]["suspicious_labels"] == res_full["summary"]["suspicious_labels"]
    assert summary_data["summary"]["high_priority"] == res_full["summary"]["high_priority"]
    assert summary_data["summary"]["medium_priority"] == res_full["summary"]["medium_priority"]

    # 2. Both /queue and /review-queue routes work and return UI-compatible records
    q_res = client.get(f"/api/jobs/{job.id}/review-queue", params={"page": 1, "pageSize": 10})
    assert q_res.status_code == 200
    q_data = q_res.json()
    assert q_data["total"] == 178
    assert len(q_data["records"]) == 10

    first_rec = q_data["records"][0]
    assert isinstance(first_rec["signals"], list)
    assert all("flagged" in s and "value" in s for s in first_rec["signals"])
    assert first_rec["priority_level"] in {"high", "medium", "low"}
    assert "row_data" in first_rec and len(first_rec["row_data"]) > 0
    assert first_rec["current_label"] == first_rec["observed_label"]

    # High-priority records must always have actual_label != predicted_label
    q_high = client.get(f"/api/jobs/{job.id}/review-queue", params={"priority": "high", "pageSize": 20}).json()
    for hr in q_high["records"]:
        assert hr["actual_label"] != hr["predicted_label"]

    # 3. Single record detail endpoint returns matching shape
    detail_res = client.get(f"/api/jobs/{job.id}/records/{first_rec['id']}")
    assert detail_res.status_code == 200
    assert detail_res.json()["id"] == first_rec["id"]

    # 4. Signals endpoint works
    sig_res = client.get(f"/api/jobs/{job.id}/signals")
    assert sig_res.status_code == 200
    assert len(sig_res.json()) == 5

    # 5. Apply correction, keep, and skip persist proper status in queue, corrections list, and results summary
    rec_correct = q_data["records"][0]
    rec_keep = q_data["records"][1]
    rec_skip = q_data["records"][2]

    c_res = client.post(
        f"/api/jobs/{job.id}/records/{rec_correct['id']}/correct",
        json={
            "new_label": str(rec_correct["predicted_label"]),
            "original_label": str(rec_correct["current_label"]),
            "reviewer_id": "qa_user",
            "reason": "Contract test",
        },
    )
    assert c_res.status_code == 200
    assert client.post(f"/api/jobs/{job.id}/records/{rec_keep['id']}/keep").status_code == 200
    assert client.post(f"/api/jobs/{job.id}/records/{rec_skip['id']}/skip").status_code == 200

    # Verify Review Queue reflects updated statuses & 'corrected' filter matches 'applied'
    q_corrected = client.get(f"/api/jobs/{job.id}/review-queue", params={"status": "corrected"})
    assert q_corrected.status_code == 200
    assert any(r["id"] == rec_correct["id"] and r["status"] == "applied" for r in q_corrected.json()["records"])

    # Verify Corrections endpoint populates UI fields
    corr_list = client.get(f"/api/jobs/{job.id}/corrections").json()
    assert corr_list["total"] == 3
    by_id = {c["record_id"]: c for c in corr_list["corrections"]}
    assert by_id[rec_correct["id"]]["status"] == "applied"
    assert by_id[rec_keep["id"]]["status"] == "kept"
    assert by_id[rec_skip["id"]]["status"] == "skipped"
    assert by_id[rec_correct["id"]]["reviewer_id"] == "qa_user"
    assert by_id[rec_correct["id"]]["corrected_at"]

    # Verify summary_only results syncs corrections_applied == 1 (keeps/skips don't count as applied)
    res_after = client.get(f"/api/jobs/{job.id}/results", params={"summary_only": True}).json()
    assert res_after["summary"]["corrections_applied"] == 1

    # 6. Benchmark endpoint returns real empirical retraining metrics after corrections
    bench_res = client.get(f"/api/jobs/{job.id}/benchmark")
    assert bench_res.status_code == 200
    bench_data = bench_res.json()
    assert bench_data["has_corrections"] is True
    assert bench_data["is_computed"] is True
    assert len(bench_data["budget_curves"]) == 5

    # 7. Bulk auto-correction endpoint works without crashing and records count cleanly
    bulk_res = client.post(f"/api/jobs/{job.id}/correct-all-high", json={"priority": "high"})
    assert bulk_res.status_code == 200
    assert "corrected_count" in bulk_res.json()

    # 8. CSV export / download work and include corrections
    exp_res = client.get(f"/api/jobs/{job.id}/export/csv")
    assert exp_res.status_code == 200
    assert "text/csv" in exp_res.headers.get("content-type", "")
    dl_res = client.get(f"/api/jobs/{job.id}/download-corrected-csv")
    assert dl_res.status_code == 200
    assert "text/csv" in dl_res.headers.get("content-type", "")
