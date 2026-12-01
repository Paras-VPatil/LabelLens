"""
Export Top-K (default 100) flagged rows for manual real-noise auditing (T8).
Leaves reviewer_verdict and reviewer_notes blank for human annotation.

Usage:
    python scripts/export_audit_sample.py --dataset adult --top-k 100 --output artifacts/results/audit_adult_top100.csv
"""

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

import numpy as np
import pandas as pd

from labellens.ingestion.loader import DataLoader
from labellens.ingestion.preprocessor import DataPreprocessor
from labellens.evaluation.protocol import extract_train_artifacts
from labellens.prioritization.benefit_model import ExpectedBenefitModel
from labellens.prioritization.priority_engine import PriorityRankingEngine


def export_audit_sample(
    dataset: str = "adult",
    top_k: int = 100,
    max_rows: int = 3000,
    seed: int = 42,
    output_path: str = "artifacts/results/audit_adult_top100.csv",
) -> Path:
    loader = DataLoader()
    df = loader.load_builtin_dataset(dataset)
    target_col = "income" if dataset == "adult" else "target"

    if max_rows and len(df) > max_rows:
        from sklearn.model_selection import train_test_split
        df, _ = train_test_split(df, train_size=max_rows, stratify=df[target_col], random_state=seed)
        df = df.reset_index(drop=True)

    X_raw, y_raw = loader.split_features_target(df, target_column=target_col)
    prep = DataPreprocessor(scaling="standard")
    X_clean, y_clean = prep.fit_transform(X_raw, y_raw)
    class_names = [str(c) for c in prep.label_encoder.classes_]

    arts = extract_train_artifacts(X_clean, y_clean, seed=seed, n_oof_splits=5)
    weights = {"signal_a": 0.25, "signal_b": 0.25, "signal_c": 0.25, "signal_d": 0.25}
    bm = ExpectedBenefitModel(weights=weights)
    benefits = bm.compute_expected_benefit(
        X=X_clean, y=y_clean, oof_probs=arts["oof_probs"], signals_dict=arts["signals"], weights=weights
    )
    ranked_df = PriorityRankingEngine(weights=weights).rank(
        signal_a=arts["signals"]["signal_a"],
        signal_b=arts["signals"]["signal_b"],
        signal_c=arts["signals"]["signal_c"],
        signal_d=arts["signals"]["signal_d"],
        signal_e=arts["signals"].get("signal_e"),
        expected_benefit=benefits,
        review_cost=arts["costs"],
        sample_index=np.arange(len(y_clean)),
        observed_label=y_clean,
    )

    pred_idx = np.argmax(arts["oof_probs"], axis=1)
    top_rows = ranked_df.head(min(top_k, len(ranked_df)))

    out_records = []
    for _, r in top_rows.iterrows():
        s_idx = int(r["sample_index"])
        orig_row = X_raw.iloc[s_idx]
        feat_dict = {str(k): (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)) for k, v in orig_row.items()}
        out_records.append({
            "row_id": f"rec-{s_idx}",
            "sample_index": s_idx,
            "features": json.dumps(feat_dict),
            "given_label": str(y_raw.iloc[s_idx]),
            "predicted_label": class_names[int(pred_idx[s_idx])],
            "oof_confidence": round(float(np.max(arts["oof_probs"][s_idx])), 4),
            "priority_score": round(float(r["priority_score"]), 4),
            "reviewer_verdict": "",
            "reviewer_notes": "",
        })

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out_records).to_csv(out_file, index=False)
    return out_file


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export Top-K flagged rows for manual review audit.")
    parser.add_argument("--dataset", default="adult", help="Dataset name (adult, breast_cancer, wine, digits, iris)")
    parser.add_argument("--top-k", type=int, default=100, help="Number of flagged rows to export")
    parser.add_argument("--max-rows", type=int, default=3000, help="Max dataset rows (stratified subsample)")
    parser.add_argument("--output", default="artifacts/results/audit_adult_top100.csv", help="Output CSV path")
    args = parser.parse_args()

    out = export_audit_sample(dataset=args.dataset, top_k=args.top_k, max_rows=args.max_rows, output_path=args.output)
    print(f"Exported audit sample to {out}")
