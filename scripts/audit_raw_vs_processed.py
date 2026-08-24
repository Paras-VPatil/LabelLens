"""
Audit Script: Demonstrating Raw X vs Processed X Integrity and NaN/Inf Imputation Verification.
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_wine

sys.path.insert(0, os.path.abspath("src"))

from labellens.ingestion import DataLoader, DataProfiler, DataPreprocessor, ingest_dataset


def audit():
    loader = DataLoader()

    print("=" * 80)
    print(" TASK-001 AUDIT: RAW DATA INTEGRITY & IMPUTATION VERIFICATION")
    print("=" * 80)

    # ---------------------------------------------------------
    # 1. BREAST CANCER: RAW VS PROCESSED VS SKLEARN
    # ---------------------------------------------------------
    print("\n[1] BREAST CANCER WISCONSIN")
    print("-" * 60)
    cancer_ref = load_breast_cancer()
    df_cancer = loader.load_builtin_dataset("breast_cancer")
    X_cancer_raw, y_cancer_raw = loader.split_features_target(df_cancer, "target")
    X_cancer_proc, y_cancer_proc, meta_cancer = ingest_dataset(df_cancer, "target", "breast_cancer")

    raw_exact_match = np.array_equal(X_cancer_raw.values, cancer_ref.data)
    print(f"RAW X vs sklearn.data exact match : {raw_exact_match}")
    print("First 2 samples RAW X (Original floating point values):")
    print(X_cancer_raw.values[:2, :4])
    print("First 2 samples PROCESSED X (StandardScaler transformed):")
    print(X_cancer_proc[:2, :4])
    print(f"NaN count in Processed X : {np.isnan(X_cancer_proc).sum()}")
    print(f"Inf count in Processed X : {np.isinf(X_cancer_proc).sum()}")

    # ---------------------------------------------------------
    # 2. WINE: RAW VS PROCESSED VS SKLEARN
    # ---------------------------------------------------------
    print("\n[2] WINE DATASET")
    print("-" * 60)
    wine_ref = load_wine()
    df_wine = loader.load_builtin_dataset("wine")
    X_wine_raw, y_wine_raw = loader.split_features_target(df_wine, "target")
    X_wine_proc, y_wine_proc, meta_wine = ingest_dataset(df_wine, "target", "wine")

    raw_exact_match_wine = np.array_equal(X_wine_raw.values, wine_ref.data)
    print(f"RAW X vs sklearn.data exact match : {raw_exact_match_wine}")
    print("First 2 samples RAW X (Original float values):")
    print(X_wine_raw.values[:2, :4])
    print("First 2 samples PROCESSED X (StandardScaler transformed):")
    print(X_wine_proc[:2, :4])
    print(f"NaN count in Processed X : {np.isnan(X_wine_proc).sum()}")
    print(f"Inf count in Processed X : {np.isinf(X_wine_proc).sum()}")

    # ---------------------------------------------------------
    # 3. ADULT INCOME: MISSING VALUES & IMPUTATION VERIFICATION
    # ---------------------------------------------------------
    print("\n[3] ADULT INCOME DATASET")
    print("-" * 60)
    df_adult = loader.load_builtin_dataset("adult")
    X_adult_raw, y_adult_raw = loader.split_features_target(df_adult, "income")
    
    profiler = DataProfiler()
    profile_adult = profiler.profile(X_adult_raw, y_adult_raw, "adult")

    print(f"RAW Adult total missing cells     : {profile_adult['total_missing_cells']}")
    print(f"RAW Adult missing breakdown per column:")
    for col, count in profile_adult["missing_values_per_column"].items():
        if count > 0:
            print(f"  - {col:16s}: {count} missing cells")

    X_adult_proc, y_adult_proc, meta_adult = ingest_dataset(df_adult, "income", "adult")

    nan_count = int(np.isnan(X_adult_proc).sum())
    inf_count = int(np.isinf(X_adult_proc).sum())

    print(f"\nPROCESSED Adult X shape           : {X_adult_proc.shape}")
    print(f"PROCESSED Adult NaN count (X)     : {nan_count}")
    print(f"PROCESSED Adult Inf count (X)     : {inf_count}")

    print("\n" + "=" * 80)
    print(" IMPUTATION AUDIT PIPELINE CONVERTED:")
    print(f" Raw Adult: {profile_adult['total_missing_cells']} missing cells -> Imputation -> Processed Adult: {nan_count} NaN, {inf_count} Inf")
    print("=" * 80)


if __name__ == "__main__":
    audit()
