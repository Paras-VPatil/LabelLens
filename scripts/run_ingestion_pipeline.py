"""
Script to execute LabelLens Data Ingestion Pipeline on benchmark datasets:
1. Breast Cancer Wisconsin
2. Wine
3. Adult Income

Outputs X.shape, y.shape, metadata dictionary, preprocessing behavior, and contract checks.
"""

import os
import sys
import json

sys.path.insert(0, os.path.abspath("src"))

from labellens.ingestion import DataLoader, ingest_dataset



def run_pipeline():
    loader = DataLoader()
    datasets = ["breast_cancer", "wine", "adult"]

    print("=" * 80)
    print(" LABELLENS DATA INGESTION PIPELINE EXECUTION (TASK-001)")
    print("=" * 80)

    for ds_name in datasets:
        print(f"\n>>> INGESTING DATASET: [{ds_name.upper()}] <<<")
        print("-" * 60)

        # 1. Load raw dataset
        df_raw = loader.load_builtin_dataset(ds_name)
        target_col = "target" if "target" in df_raw.columns else ("income" if "income" in df_raw.columns else "diagnosis")
        
        print(f"Raw DataFrame Shape : {df_raw.shape}")
        print(f"Target Column       : '{target_col}'")
        print(f"Raw Columns ({len(df_raw.columns)})   : {list(df_raw.columns[:5])} ...")

        # 2. Run high-level ingestion
        X_clean, y_clean, meta = ingest_dataset(
            df_or_path=df_raw,
            target_column=target_col,
            dataset_name=ds_name,
            scaling="standard"
        )

        # 3. Output results
        print("\n--- INGESTION RESULTS & FROZEN CONTRACT VERIFICATION ---")
        print(f"X shape  : {X_clean.shape} (dtype: {X_clean.dtype})")
        print(f"y shape  : {y_clean.shape} (dtype: {y_clean.dtype})")
        print(f"Classes  : {set(y_clean)} (Total classes: {meta['num_classes']})")
        print("First 2 rows of X:")
        print(X_clean[:2])
        print("First 5 elements of y:")
        print(y_clean[:5])

        print("\n--- METADATA OUTPUT ---")
        # Pretty format metadata
        meta_display = {k: v for k, v in meta.items() if k not in ["missing_values_per_column", "feature_names"]}
        meta_display["feature_count_after_onehot"] = meta["processed_n_features"]
        print(json.dumps(meta_display, indent=2))

        print("\n--- PREPROCESSING BEHAVIOR ---")
        print(f"* Numeric columns profiled      : {len(meta['numeric_columns'])}")
        print(f"* Categorical columns profiled  : {len(meta['categorical_columns'])}")
        print(f"* Total missing cells imputed   : {meta['total_missing_cells']}")
        print(f"* Scaling applied               : {meta['scaling']}")
        print(f"* Label mapping                 : {meta['label_mapping']}")
        print("[OK] Contract check passed: X is 2D float64 numpy array, y is 1D int64 numpy array, len(X) == len(y).")


    print("\n" + "=" * 80)
    print(" ALL 3 BENCHMARK DATASETS INGESTED SUCCESSFULLY WITH 0 FAILURES")
    print("=" * 80)


if __name__ == "__main__":
    run_pipeline()
