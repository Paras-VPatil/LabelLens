"""
Score a human-filled audit CSV and report flag precision with 95% Wilson CI (T8).

Validates reviewer_verdict entries ('error'/'1'/'yes'/'true' vs 'clean'/'0'/'no'/'false').
Rejects unfilled verdicts rather than guessing.

Usage:
    python scripts/score_audit.py artifacts/results/audit_adult_top100.csv
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, Any
import numpy as np
import pandas as pd


TRUE_TOKENS = {"1", "true", "yes", "y", "error", "wrong", "mislabelled", "mislabeled"}
FALSE_TOKENS = {"0", "false", "no", "n", "clean", "valid", "correct", "ok"}


def wilson_ci_95(successes: int, total: int) -> tuple[float, float]:
    """Compute exact 95% Wilson score confidence interval for binomial proportion."""
    if total <= 0:
        return 0.0, 0.0
    z = 1.96
    p = successes / total
    denom = 1.0 + (z ** 2) / total
    center = (p + (z ** 2) / (2.0 * total)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * total)) / total)) / denom
    return round(float(max(0.0, center - half)), 4), round(float(min(1.0, center + half)), 4)


def score_audit_csv(csv_path: str | Path) -> Dict[str, Any]:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Audit CSV not found: {path}")

    df = pd.read_csv(path)
    if "reviewer_verdict" not in df.columns:
        raise ValueError("CSV must contain 'reviewer_verdict' column.")

    verdicts = df["reviewer_verdict"].fillna("").astype(str).str.strip().str.lower()
    filled_mask = verdicts != ""
    n_filled = int(filled_mask.sum())
    if n_filled == 0:
        raise ValueError(
            "No reviewer_verdict entries found. Populate 'reviewer_verdict' with 'error'/'1' or 'clean'/'0' before scoring."
        )

    pos = 0
    neg = 0
    invalid = []
    for val in verdicts[filled_mask]:
        if val in TRUE_TOKENS:
            pos += 1
        elif val in FALSE_TOKENS:
            neg += 1
        else:
            invalid.append(val)

    if invalid:
        raise ValueError(f"Unrecognized reviewer_verdict tokens: {invalid[:5]}")

    total_scored = pos + neg
    precision = pos / total_scored
    ci_lo, ci_hi = wilson_ci_95(pos, total_scored)

    return {
        "file": str(path),
        "total_rows": int(len(df)),
        "scored_rows": total_scored,
        "confirmed_errors": pos,
        "confirmed_clean": neg,
        "flag_precision": round(precision, 4),
        "ci_95_low": ci_lo,
        "ci_95_high": ci_hi,
        "ci_method": "wilson_95",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score human-annotated LabelLens audit CSV.")
    parser.add_argument("csv_path", help="Path to filled audit CSV")
    args = parser.parse_args()

    res = score_audit_csv(args.csv_path)
    print(f"Audit Precision Summary for {res['file']}:")
    print(f"  Scored: {res['scored_rows']} / {res['total_rows']} rows")
    print(f"  Confirmed Errors: {res['confirmed_errors']}")
    print(f"  Precision: {res['flag_precision']:.4f} (95% Wilson CI: [{res['ci_95_low']:.4f}, {res['ci_95_high']:.4f}])")
