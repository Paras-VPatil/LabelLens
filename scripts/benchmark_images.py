"""
Multi-seed image modality benchmark under the leakage-free LabelLens protocol
(src/labellens/evaluation/protocol.py).

Runs offline on synthetic RGB image archive features (ImageFolderAdapter)
across uniform and instance_dependent 10% label noise and writes results to
artifacts/results/image_benchmark_summary.csv.
"""

import io
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from labellens.data.adapters.image_adapter import ImageFolderAdapter
from labellens.evaluation.protocol import run_multi_seed_protocol


def build_offline_image_dataset(n_per_class: int = 60, seed: int = 42):
    rng = np.random.default_rng(seed)
    class_colors = {
        0: (210, 45, 45),
        1: (45, 205, 55),
        2: (45, 65, 215),
    }
    with tempfile.TemporaryDirectory() as td:
        zpath = Path(td) / "bench_images.zip"
        with zipfile.ZipFile(zpath, "w") as zf:
            for cls_id, base_rgb in class_colors.items():
                for i in range(n_per_class):
                    arr = np.zeros((32, 32, 3), dtype=np.uint8)
                    for c in range(3):
                        noise = rng.integers(-35, 36, size=(32, 32))
                        arr[:, :, c] = np.clip(base_rgb[c] + noise, 0, 255).astype(np.uint8)
                    buf = io.BytesIO()
                    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
                    zf.writestr(f"cls_{cls_id}/img_{i:03d}.png", buf.getvalue())
        df = ImageFolderAdapter().load(zpath)
    X_cols = [c for c in df.columns if c != "target"]
    X = df[X_cols].to_numpy(dtype=np.float64)
    y = df["target"].str.replace("cls_", "").astype(int).to_numpy()
    return X, y


def main():
    X, y = build_offline_image_dataset(n_per_class=60, seed=42)
    frames = []
    for noise_type in ("uniform", "instance_dependent"):
        res = run_multi_seed_protocol(
            X_raw=X,
            y_clean=y,
            dataset_name="synthetic_images_zip",
            seeds=tuple(range(5)),
            test_size=0.30,
            noise_type=noise_type,
            noise_rate=0.10,
            budgets=(0.10,),
            model_name="logistic_regression",
            n_random_draws=10,
        )
        frames.append(res["summary"])
    out_df = pd.concat(frames, ignore_index=True)
    out_path = Path("artifacts/results/image_benchmark_summary.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"Saved image benchmark -> {out_path}")
    print(
        out_df[
            [
                "noise_type",
                "strategy",
                "recall_at_k_mean",
                "recall_at_k_ci95",
                "f1_macro_mean",
                "f1_recovery_mean",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
