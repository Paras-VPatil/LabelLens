"""
Generate Signal D Artifacts for LabelLens Datasets (TASK-006).

Computes Feature-Space Outlierness (Signal D) for:
1. Breast Cancer Wisconsin
2. Wine
3. Adult Income

Saves results under:
  data/signals/<dataset_name>/signal_d/seed_42/
    signal_d.npy
    manifest.json
"""

import os
import sys
import time
import numpy as np

# Ensure src directory is in sys.path
sys.path.insert(0, os.path.abspath("src"))

from labellens.ingestion import DataLoader, ingest_dataset
from labellens.signals.signal_d_outlierness import (
    compute_outlierness_signal,
    save_signal_d_artifacts,
)


def generate_all_signal_d_artifacts(seed: int = 42, overwrite: bool = True):
    loader = DataLoader()
    datasets = [
        ("breast_cancer", "target", "Breast Cancer Wisconsin"),
        ("wine", "target", "Wine Classification"),
        ("adult", "income", "Adult Income Census"),
    ]

    print("=" * 80)
    print(f" LABELLENS SIGNAL D ARTIFACT GENERATION (SEED = {seed})")
    print("=" * 80)

    for ds_name, target_col, display_name in datasets:
        print(f"\nProcessing Dataset: {display_name} ({ds_name})...")
        t0 = time.perf_counter()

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

        # Compute Signal D
        t_start = time.perf_counter()
        s_d, signal_meta = compute_outlierness_signal(
            X=X_clean,
            seed=seed,
            n_estimators=200,
            n_neighbors=20,
            isolation_forest_weight=0.5,
            lof_weight=0.5,
            metadata=meta,
        )
        t_compute = time.perf_counter() - t_start

        # Define output directory with seed subfolder to avoid collisions
        output_dir = os.path.join("data", "signals", ds_name, "signal_d", f"seed_{seed}")
        saved_path = save_signal_d_artifacts(s_d, signal_meta, output_dir, overwrite=overwrite)
        t_total = time.perf_counter() - t0

        print(f"  Outlierness Signal D Computed in {t_compute:.3f}s (Total pipeline: {t_total:.3f}s)")
        print(f"  Artifact Location : {saved_path}")
        print(f"  Score Min / Max   : {s_d.min():.4f} / {s_d.max():.4f}")
        print(f"  Score Mean (Std)  : {s_d.mean():.4f} ({s_d.std():.4f})")
        print(f"  NaN Count / Inf   : {np.isnan(s_d).sum()} / {np.isinf(s_d).sum()}")
        print(f"  Range Check [0,1] : {'PASS' if (s_d.min() >= 0 and s_d.max() <= 1) else 'FAIL'}")

    print("\n" + "=" * 80)
    print(" SIGNAL D ARTIFACT GENERATION COMPLETED SUCCESSFULLY FOR ALL DATASETS")
    print("=" * 80)


if __name__ == "__main__":
    generate_all_signal_d_artifacts()
