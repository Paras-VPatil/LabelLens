"""
End-to-end tests for native image dataset support (.zip folders, metadata CSV,
offline visual feature extraction, ML detection pipeline, and FastAPI image preview).
"""

import io
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from fastapi.testclient import TestClient

from backend.app.main import app
from labellens.data.adapters.image_adapter import ImageFolderAdapter
from labellens.ingestion.loader import DataLoader
from labellens.ingestion.preprocessor import DataPreprocessor
from labellens.baseline.oof_estimator import OutOfFoldEstimator
from labellens.prioritization.priority_engine import PriorityRankingEngine
from labellens.signals.signal_extractor import SignalExtractor


def _make_synthetic_image_zip(zip_path: Path, n_per_class: int = 12, use_csv: bool = False) -> Path:
    rng = np.random.default_rng(42)
    class_colors = {
        "red": (220, 40, 40),
        "green": (40, 210, 50),
        "blue": (40, 60, 220),
    }
    rows = []
    with zipfile.ZipFile(zip_path, "w") as zf:
        for cls_name, base_rgb in class_colors.items():
            for i in range(n_per_class):
                arr = np.zeros((32, 32, 3), dtype=np.uint8)
                for c in range(3):
                    val = np.clip(base_rgb[c] + rng.integers(-25, 26, size=(32, 32)), 0, 255)
                    arr[:, :, c] = val.astype(np.uint8)
                im = Image.fromarray(arr, mode="RGB")
                buf = io.BytesIO()
                im.save(buf, format="PNG")
                member = f"dataset/{cls_name}/{cls_name}_{i:02d}.png"
                zf.writestr(member, buf.getvalue())
                rows.append((member, cls_name))
        if use_csv:
            csv_lines = ["image_path,label"] + [f"{m},{lbl}" for m, lbl in rows]
            zf.writestr("labels.csv", "\n".join(csv_lines))
    return zip_path


def test_image_folder_adapter_and_ml_pipeline(tmp_path):
    zip_path = _make_synthetic_image_zip(tmp_path / "colors.zip", n_per_class=15)
    adapter = ImageFolderAdapter()
    assert adapter.detect(zip_path) is True

    loader = DataLoader()
    df = loader.load(zip_path)
    assert len(df) == 45
    assert "target" in df.columns
    assert set(df["target"].unique()) == {"red", "green", "blue"}
    assert df.attrs.get("modality") == "image"
    assert len(df.attrs.get("image_relpaths", [])) == 45

    X_raw, y_raw = loader.split_features_target(df, "target")
    # Inject 3 synthetic label flips on training matrix to verify detection
    y_noisy = y_raw.copy()
    y_noisy.iloc[0] = "blue"
    y_noisy.iloc[16] = "red"
    y_noisy.iloc[31] = "green"

    pre = DataPreprocessor(scaling="standard", task_type="classification")
    X_clean, y_clean = pre.fit_transform(X_raw, y_noisy)

    oof = OutOfFoldEstimator(n_splits=3, random_state=42).fit_predict(X_clean, y_clean)
    signals = SignalExtractor(random_state=42).extract_all_signals(
        X=X_clean, y=y_clean, oof_probs=oof["oof_probs"], all_model_oof=oof["all_model_oof"]
    )
    queue = PriorityRankingEngine().rank_candidates(
        X=X_clean, y=y_clean, signals_dict=signals, oof_probs=oof["oof_probs"]
    )
    assert len(queue) == 45
    # At least one injected flip should appear in the top 5 ranked candidates
    top5 = set(queue["sample_index"].head(5).tolist())
    assert len(top5.intersection({0, 16, 31})) >= 1


def test_image_zip_metadata_csv_and_zip_slip_guard(tmp_path):
    zip_path = _make_synthetic_image_zip(tmp_path / "with_csv.zip", n_per_class=6, use_csv=True)
    adapter = ImageFolderAdapter()
    df = adapter.load(zip_path)
    assert len(df) == 18
    assert set(df["target"].unique()) == {"red", "green", "blue"}
    assert adapter._is_safe_zip_member("../evil.png") is False
    assert adapter._is_safe_zip_member("dataset/red/red_00.png") is True


def test_image_zip_fastapi_upload_job_and_preview(tmp_path):
    zip_path = _make_synthetic_image_zip(tmp_path / "api_images.zip", n_per_class=10)
    with TestClient(app) as client:
        with open(zip_path, "rb") as f:
            up_res = client.post(
                "/api/datasets/upload",
                files={"file": ("api_images.zip", f, "application/zip")},
            )
        assert up_res.status_code == 201
        ds = up_res.json()
        assert ds["file_type"] == "image_zip"
        assert ds["num_rows"] == 30

        # Run job synchronously via job_service or async endpoint; use job_service for deterministic wait
        from backend.app.services.job_service import job_service
        job = job_service.create_job(
            dataset_id=ds["id"],
            config={"n_folds": 2, "random_state": 42},
            run_in_background=False,
        )
        assert job.status == "completed"

        q_res = client.get(f"/api/jobs/{job.id}/review-queue", params={"page": 1, "pageSize": 5})
        assert q_res.status_code == 200
        recs = q_res.json()["records"]
        assert len(recs) == 5
        assert "image_url" in recs[0]
        assert recs[0]["image_url"].startswith(f"/api/datasets/{ds['id']}/images/")

        # Fetch actual image preview bytes
        img_res = client.get(recs[0]["image_url"])
        assert img_res.status_code == 200
        assert img_res.headers.get("content-type", "").startswith("image/")
        assert len(img_res.content) > 50
