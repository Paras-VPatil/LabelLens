"""
Generate Review Cost Artifacts for LabelLens Datasets (TASK 3.2).

Computes Review Cost Estimation for:
1. Breast Cancer Wisconsin
2. Wine
3. Adult Income

Saves results under:
  data/scoring/<dataset_name>/review_cost/
    review_cost.npy
    manifest.json
"""

import os
import sys
import time
import numpy as np

# Ensure src directory is in sys.path
sys.path.insert(0, os.path.abspath("src"))

from labellens.ingestion import DataLoader, ingest_dataset
from labellens.scoring.review_cost import (
    compute_review_cost,
    save_review_cost_artifacts,
)


def generate_all_review_cost_artifacts(overwrite: bool = True):
    loader = DataLoader()
    datasets = [
        ("breast_cancer", "target", "Breast Cancer Wisconsin"),
        ("wine", "target", "Wine Classification"),
        ("adult", "income", "Adult Income Census"),
    ]

    print("=" * 80)
    print(" LABELLENS REVIEW COST ARTIFACT GENERATION (TASK 3.2)")
    print("=" * 80)

    results = {}

    for ds_name, target_col, display_name in datasets:
        print(f"\nProcessing Dataset: {display_name} ({ds_name})...")
        t0 = time.perf_counter()

        try:
            # Load and ingest dataset
            df_raw = loader.load_builtin_dataset(ds_name)
            X_clean, y_clean, meta = ingest_dataset(
                df_or_path=df_raw,
                target_column=target_col,
                dataset_name=ds_name,
                scaling="standard",
            )

            n_samples, n_features = X_clean.shape
            print(f"  Shape: ({n_samples}, {n_features}) | Task: {meta.get('task_type', 'unknown')}")

            # Compute Review Cost
            t_start = time.perf_counter()
            review_cost, cost_meta = compute_review_cost(
                X=X_clean,
                y=y_clean,
                metadata=meta,
                ambiguity_weight=0.7,
                class_complexity_weight=0.3,
                epsilon=1e-6,
            )
            t_compute = time.perf_counter() - t_start

            # Define output directory
            output_dir = os.path.join("data", "scoring", ds_name, "review_cost")
            saved_path = save_review_cost_artifacts(
                review_cost, cost_meta, output_dir, overwrite=overwrite
            )
            t_total = time.perf_counter() - t0

            print(f"  Review Cost Computed in {t_compute:.3f}s (Total pipeline: {t_total:.3f}s)")
            print(f"  Artifact Location : {saved_path}")
            print(f"  Cost Min / Max    : {review_cost.min():.6f} / {review_cost.max():.6f}")
            print(f"  Cost Mean (Std)   : {review_cost.mean():.6f} ({review_cost.std():.6f})")
            print(f"  Finite / >0 Check : {'PASS' if (np.all(np.isfinite(review_cost)) and np.all(review_cost > 0)) else 'FAIL'}")

            results[ds_name] = {
                "shape": review_cost.shape,
                "min": review_cost.min(),
                "max": review_cost.max(),
                "mean": review_cost.mean(),
                "std": review_cost.std(),
                "saved_path": str(saved_path),
            }

        except Exception as e:
            print(f"  [SKIPPED/WARNING] Could not process dataset '{ds_name}': {e}")

    print("\n" + "=" * 80)
    print(" REVIEW COST ARTIFACT GENERATION COMPLETED")
    print("=" * 80)
    return results


if __name__ == "__main__":
    generate_all_review_cost_artifacts()
