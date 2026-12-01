"""
Single-Command Reproducible Experiment Suite for LabelLens (T1-T9 + Optional).

Regenerates every table in `artifacts/results/` and every figure in `artifacts/figures/`:
  - Multi-seed held-out clean-test protocol across 5 datasets:
      breast_cancer, wine, iris, adult (stratified 1,500 subsample), digits
  - 3 noise models: uniform, class_conditional, instance_dependent
  - 3 noise rates: 5%, 10%, 20% across review budgets 5%, 10%, 20%
  - 8 ranking strategies: random (multi-draw avg), uncertainty_only (A),
      neighborhood_only (B), ensemble_only (C), outlier_only (D),
      labellens (full default 0.25 fusion), cleanlab, oracle
  - Mean and 95% t-confidence intervals per seed configuration
  - Leave-one-signal-out ablation + Equal vs Config vs Dev-tuned weights
  - Optional: OOF probability calibration check + Confident Learning noise-rate interval
  - Real-noise audit sample export for UCI Adult (top-100 blank template)
  - Full run manifest JSON (git hash, package versions, seeds, configs, runtime)

Usage:
    python scripts/reproduce_all.py
    python scripts/reproduce_all.py --quick   # Fast smoke run (2 seeds, 2 datasets)
"""

import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List

os.environ["LOKY_MAX_CPU_COUNT"] = "4"
warnings.filterwarnings("ignore", category=UserWarning)

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from labellens.ingestion.loader import DataLoader
from labellens.ingestion.preprocessor import DataPreprocessor
from labellens.evaluation.protocol import (
    DEFAULT_FUSION_WEIGHTS,
    CONFIG_SPEC_WEIGHTS,
    run_multi_seed_protocol,
    run_ablation_and_weight_study,
    extract_train_artifacts,
)
from scripts.export_audit_sample import export_audit_sample


STRATEGY_STYLES = {
    "labellens": ("LabelLens (Fusion)", "#2563eb", "o", "-"),
    "cleanlab": ("Cleanlab (CL)", "#059669", "D", "-"),
    "uncertainty_only": ("Signal A (Uncertainty)", "#7c3aed", "^", "--"),
    "neighborhood_only": ("Signal B (Neighborhood)", "#0891b2", "P", "--"),
    "ensemble_only": ("Signal C (Ensemble)", "#d97706", "X", "-."),
    "outlier_only": ("Signal D (Outlierness)", "#dc2626", "v", ":"),
    "random": ("Random Review", "#ea580c", "s", "-."),
    "oracle": ("Oracle Ranker", "#111827", "*", "-"),
}


def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT_DIR, text=True).strip()
    except Exception:
        return "unknown"


def get_package_versions() -> Dict[str, str]:
    pkgs = {}
    for name in ["numpy", "pandas", "scipy", "scikit-learn", "xgboost", "lightgbm", "cleanlab", "fastapi", "pydantic", "matplotlib"]:
        try:
            mod_name = "sklearn" if name == "scikit-learn" else name
            mod = __import__(mod_name)
            pkgs[name] = str(getattr(mod, "__version__", "installed"))
        except Exception:
            pkgs[name] = "not-installed"
    return pkgs


def load_encoded_dataset(ds_key: str, target_col: str, max_rows: int | None = None):
    loader = DataLoader()
    df = loader.load_builtin_dataset(ds_key)
    if max_rows is not None and len(df) > max_rows:
        df, _ = train_test_split(df, train_size=max_rows, stratify=df[target_col], random_state=42)
        df = df.reset_index(drop=True)
    X_raw, y_raw = loader.split_features_target(df, target_column=target_col)
    X_enc, y_enc = DataPreprocessor(scaling="none").fit_transform(X_raw, y_raw)
    return X_enc, y_enc


def plot_strategy_curve_with_ci(
    summary_df: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    save_path: Path,
) -> None:
    """Plot Recall@K or Clean-Test F1 vs Review Budget across all strategies with 95% CI bands."""
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    sub_10 = summary_df[np.isclose(summary_df["noise_rate"], 0.10)]
    if len(sub_10) == 0:
        sub_10 = summary_df

    base_row = sub_10[sub_10["strategy"] == "no_review"]
    base_val = float(base_row[f"{metric}_mean"].iloc[0]) if len(base_row) else None
    ceil_row = sub_10[sub_10["strategy"] == "clean_train_ceiling"]
    ceil_val = float(ceil_row[f"{metric}_mean"].iloc[0]) if len(ceil_row) else None

    budgets = sorted(sub_10[sub_10["budget"].between(0.01, 0.99)]["budget"].unique())

    for strat_key, (label, color, marker, ls) in STRATEGY_STYLES.items():
        s_df = sub_10[sub_10["strategy"] == strat_key].sort_values("budget")
        if len(s_df) == 0:
            continue
        xs = [b * 100.0 for b in s_df["budget"]]
        ys = list(s_df[f"{metric}_mean"])
        cis = list(s_df[f"{metric}_ci95"])
        if metric == "f1_macro" and base_val is not None:
            xs = [0.0] + xs
            ys = [base_val] + ys
            cis = [0.0] + cis
        elif metric == "recall_at_k":
            xs = [0.0] + xs
            ys = [0.0] + ys
            cis = [0.0] + cis

        ax.plot(xs, ys, label=label, color=color, marker=marker, linestyle=ls, linewidth=2.0)
        lo = np.array(ys) - np.array(cis)
        hi = np.array(ys) + np.array(cis)
        ax.fill_between(xs, lo, hi, color=color, alpha=0.10)

    if metric == "f1_macro" and ceil_val is not None:
        ax.axhline(ceil_val, color="#6b7280", linestyle="--", alpha=0.75, label=f"Clean Train Ceiling ({ceil_val:.3f})")

    xticks = ([0.0] + [b * 100.0 for b in budgets])
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"{int(round(x))}%" for x in xticks])
    ax.set_xlabel("Review Budget (% of Training Set)", fontsize=11, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=11.5, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", ncol=2, fontsize=8, frameon=True)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_chart(ablation_df: pd.DataFrame, save_path: Path) -> None:
    """Plot ablation comparison across variants at 10% budget."""
    fig, axes = plt.subplots(1, len(ablation_df["dataset"].unique()), figsize=(12, 4.8), sharey=True)
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])

    for ax, ds_name in zip(axes, ablation_df["dataset"].unique()):
        sub = ablation_df[ablation_df["dataset"] == ds_name].sort_values("recall_at_k_mean", ascending=True)
        y_pos = np.arange(len(sub))
        colors = ["#2563eb" if "tuned" in v or "config" in v or "equal" in v else "#f97316" for v in sub["variant"]]
        ax.barh(y_pos, sub["recall_at_k_mean"], xerr=sub["recall_at_k_ci95"], color=colors, capsize=3, alpha=0.9)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sub["variant"], fontsize=9)
        ax.set_xlabel("Recall @ 10% Budget", fontsize=10, fontweight="bold")
        ax.set_title(f"{ds_name} (Instance 10% Noise)", fontsize=10.5, fontweight="bold")
        ax.grid(axis="x", linestyle=":", alpha=0.6)

    fig.suptitle("Leave-One-Signal-Out Ablation & Weight Comparison (±95% t-CI)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def run_optional_calibration_and_noise_estimate(seeds: List[int], out_dir: Path) -> pd.DataFrame:
    """Optional check: compare calibrated vs uncalibrated baseline OOF and noise-rate CI accuracy."""
    rows = []
    for ds_key, target_col, disp in [("breast_cancer", "target", "Breast Cancer"), ("wine", "target", "Wine")]:
        X_enc, y_enc = load_encoded_dataset(ds_key, target_col)
        for cal in [False, True]:
            _, sum_df = run_multi_seed_protocol(
                X_raw=X_enc,
                y_clean=y_enc,
                dataset_name=disp,
                seeds=seeds,
                noise_type="instance_dependent",
                noise_rate=0.10,
                budgets=(0.10,),
                n_random_draws=5,
                calibrate_oof=cal,
            )
            ll = sum_df[sum_df["strategy"] == "labellens"].iloc[0]
            rows.append({
                "dataset": disp,
                "calibrate_oof": cal,
                "n_seeds": len(seeds),
                "recall_at_10pct_mean": ll["recall_at_k_mean"],
                "recall_at_10pct_ci95": ll["recall_at_k_ci95"],
                "precision_at_10pct_mean": ll["precision_at_k_mean"],
                "f1_macro_mean": ll["f1_macro_mean"],
                "f1_macro_ci95": ll["f1_macro_ci95"],
            })

        # Also check confident learning noise-rate estimate vs true 10% injected noise on seed 0
        from labellens.synthetic.noise_generator import generate_corrupted_dataset
        from sklearn.preprocessing import StandardScaler
        X_std = StandardScaler().fit_transform(X_enc)
        _, _, y_n, err_m, _ = generate_corrupted_dataset(X_std, y_enc, {"dataset_name": ds_key}, 0.10, 42, "uniform")
        arts = extract_train_artifacts(X_std, y_n, seed=42)
        probs = arts["oof_probs"]
        K = probs.shape[1]
        thresh = np.array([float(np.mean(probs[y_n == c, c])) for c in range(K)])
        est_errs = sum(1 for i in range(len(y_n)) if any(k != y_n[i] and probs[i, k] >= thresh[k] for k in range(K)))
        p_hat = est_errs / len(y_n)
        z = 1.96
        denom = 1 + z**2 / len(y_n)
        center = (p_hat + z**2 / (2 * len(y_n))) / denom
        half = z * np.sqrt((p_hat * (1 - p_hat) + z**2 / (4 * len(y_n))) / len(y_n)) / denom
        rows[-1]["cl_est_noise_rate_seed42"] = round(p_hat, 4)
        rows[-1]["cl_est_noise_ci95"] = f"[{max(0.0, center-half):.4f}, {min(1.0, center+half):.4f}]"
        rows[-1]["true_noise_rate_seed42"] = round(float(np.mean(err_m)), 4)

    df_opt = pd.DataFrame(rows)
    df_opt.to_csv(out_dir / "optional_calibration_and_noise_ci.csv", index=False)
    return df_opt


def main(quick: bool = False):
    t_start = time.time()
    results_dir = ROOT_DIR / "artifacts" / "results"
    figures_dir = ROOT_DIR / "artifacts" / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    dataset_specs = [
        ("breast_cancer", "target", "Breast Cancer", None, 2 if quick else 20),
        ("wine", "target", "Wine", None, 2 if quick else 20),
        ("iris", "target", "Iris", None, 2 if quick else 20),
        ("adult", "income", "Adult (1500 sub)", 1500, 2 if quick else 10),
        ("digits", "target", "Digits", None, 2 if quick else 10),
    ]
    if quick:
        dataset_specs = dataset_specs[:2]

    noise_types = ["uniform", "class_conditional", "instance_dependent"]
    noise_rates = [0.10] if quick else [0.05, 0.10, 0.20]
    n_random_draws = 5 if quick else 10

    all_per_seed = []
    all_summaries = []

    print("==========================================================================")
    print("  LABELLENS T1-T9 REPRODUCIBLE EVALUATION PROTOCOL")
    print("==========================================================================", flush=True)

    for ds_key, target_col, disp_name, max_rows, n_seeds in dataset_specs:
        X_enc, y_enc = load_encoded_dataset(ds_key, target_col, max_rows=max_rows)
        seeds = list(range(n_seeds))

        for n_type in noise_types:
            ds_noise_summaries = []
            for n_rate in noise_rates:
                print(
                    f"[{disp_name}] N={len(X_enc)} D={X_enc.shape[1]} | "
                    f"noise={n_type} rate={int(n_rate*100)}% | seeds={n_seeds} draws={n_random_draws}...",
                    flush=True,
                )
                per_seed_df, sum_df = run_multi_seed_protocol(
                    X_raw=X_enc,
                    y_clean=y_enc,
                    dataset_name=disp_name,
                    seeds=seeds,
                    test_size=0.30,
                    noise_type=n_type,
                    noise_rate=n_rate,
                    budgets=(0.05, 0.10, 0.20),
                    model_name="logistic_regression",
                    n_random_draws=n_random_draws,
                    weights=DEFAULT_FUSION_WEIGHTS,
                )
                all_per_seed.append(per_seed_df)
                all_summaries.append(sum_df)
                ds_noise_summaries.append(sum_df)

            # Save intermediate summary incrementally
            pd.concat(all_summaries, ignore_index=True).to_csv(
                results_dir / "protocol_summary_all.csv", index=False
            )

            # Generate BOTH required PNG figures per dataset x noise_type (Recall + Test F1)
            combined_ds_noise = pd.concat(ds_noise_summaries, ignore_index=True)
            plot_strategy_curve_with_ci(
                combined_ds_noise,
                metric="recall_at_k",
                ylabel="Recall @ K (Fraction of True Errors Found)",
                title=f"{disp_name} ({n_type.replace('_', ' ').title()}, 10% Noise, {n_seeds} Seeds)",
                save_path=figures_dir / f"{ds_key}_{n_type}_recall.png",
            )
            plot_strategy_curve_with_ci(
                combined_ds_noise,
                metric="f1_macro",
                ylabel="Clean Held-Out Test F1-Macro",
                title=f"{disp_name} ({n_type.replace('_', ' ').title()}, 10% Noise, {n_seeds} Seeds)",
                save_path=figures_dir / f"{ds_key}_{n_type}_f1.png",
            )

    full_summary_df = pd.concat(all_summaries, ignore_index=True)
    full_per_seed_df = pd.concat(all_per_seed, ignore_index=True)
    full_summary_df.to_csv(results_dir / "protocol_summary_all.csv", index=False)
    full_per_seed_df.to_csv(results_dir / "protocol_per_seed_all.csv", index=False)

    # Compact summary at 10% noise x 10% budget
    compact_10_df = full_summary_df[
        np.isclose(full_summary_df["noise_rate"], 0.10) & np.isclose(full_summary_df["budget"], 0.10)
    ].copy()
    compact_10_df.to_csv(results_dir / "protocol_summary_10pct.csv", index=False)

    # T6: Ablation & weight study (20 seeds on BC & Wine in full mode)
    abl_seeds = list(range(2 if quick else 20))
    abl_dfs = []
    tuned_weights_by_ds = {}
    for ds_key, target_col, disp_name in [("breast_cancer", "target", "Breast Cancer"), ("wine", "target", "Wine")]:
        print(f"[Ablation] {disp_name} (instance_dependent 10%, {len(abl_seeds)} seeds)...", flush=True)
        X_enc, y_enc = load_encoded_dataset(ds_key, target_col)
        _, abl_sum, tuned_w = run_ablation_and_weight_study(
            X_raw=X_enc,
            y_clean=y_enc,
            dataset_name=disp_name,
            seeds=abl_seeds,
            noise_type="instance_dependent",
            noise_rate=0.10,
            budget=0.10,
        )
        abl_dfs.append(abl_sum)
        tuned_weights_by_ds[ds_key] = tuned_w

    ablation_all_df = pd.concat(abl_dfs, ignore_index=True)
    ablation_all_df.to_csv(results_dir / "ablation_and_weights.csv", index=False)
    plot_ablation_chart(ablation_all_df, figures_dir / "ablation_instance_10pct.png")

    # Optional: Calibration & noise CI
    print("[Optional] Running calibration & noise-rate interval check...", flush=True)
    run_optional_calibration_and_noise_estimate(seeds=list(range(2 if quick else 10)), out_dir=results_dir)

    # T8: Export blank Adult audit template
    export_audit_sample(
        dataset="adult",
        top_k=100,
        max_rows=3000,
        seed=42,
        output_path=str(results_dir / "audit_adult_top100.csv"),
    )

    elapsed = round(time.time() - t_start, 2)
    manifest = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "python_version": sys.version,
        "os": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "packages": get_package_versions(),
        "quick_mode": quick,
        "configs_used": [
            "configs/default_config.yaml",
            "configs/signals_config.yaml",
            "configs/benchmark_config.yaml",
        ],
        "datasets": [
            {"key": k, "display_name": d, "subsample_rows": m, "seeds": list(range(s))}
            for k, _, d, m, s in dataset_specs
        ],
        "default_fusion_weights_reconciled": DEFAULT_FUSION_WEIGHTS,
        "config_yaml_weights": CONFIG_SPEC_WEIGHTS,
        "dev_tuned_weights_disjoint_seeds_100_102": tuned_weights_by_ds,
        "total_runtime_seconds": elapsed,
    }
    with open(results_dir / "run_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nALL REPRODUCIBLE EXPERIMENTS COMPLETE in {elapsed}s", flush=True)
    print(f"Results written to: {results_dir}")
    print(f"Figures written to: {figures_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reproduce all LabelLens tables and figures.")
    parser.add_argument("--quick", action="store_true", help="Fast smoke run (2 seeds, 2 datasets, 1 noise rate).")
    args = parser.parse_args()
    main(quick=args.quick)
