"""
Week 4 Downstream Evaluation & Benchmark Proof Script.
Executes:
  - TASK 4.2 (Paras): Downstream Retraining & Metric Delta Report (LR, RF, XGB)
  - TASK 4.3 (Samruddhi): Priority vs Random Review Benchmark across 5%, 10%, 20% budgets and noise levels
"""

import json
import sys
from pathlib import Path

# Add src to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd

from labellens.ingestion.loader import DataLoader
from labellens.ingestion.preprocessor import DataPreprocessor
from labellens.baseline.oof_estimator import OutOfFoldEstimator
from labellens.signals.signal_extractor import SignalExtractor
from labellens.prioritization.benefit_model import ExpectedBenefitModel
from labellens.prioritization.cost_estimator import ReviewCostEstimator
from labellens.prioritization.priority_engine import PriorityRankingEngine
from labellens.correction.versioning import DatasetVersionManager
from labellens.evaluation.retrainer import DownstreamRetrainer
from labellens.evaluation.benchmark_proof import BenchmarkProofEngine
from labellens.evaluation.curves import RecoveryCurveVisualizer
from labellens.synthetic.noise_generator import create_corrupted_benchmark


def run_full_week4_benchmarks(output_dir: str = "artifacts/benchmarks"):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print("=================================================================")
    print("      LABELLENS WEEK 4 BENCHMARK & DOWNSTREAM EVALUATION         ")
    print("=================================================================\n")

    loader = DataLoader()
    preprocessor = DataPreprocessor(scaling="standard")
    retrainer = DownstreamRetrainer(random_state=42, n_folds=3)
    visualizer = RecoveryCurveVisualizer()

    datasets = [
        ("Breast Cancer", "breast_cancer", "target"),
        ("Wine", "wine", "target"),
    ]

    all_task42_summaries = []
    all_task43_summaries = []

    for disp_name, ds_name, target_col in datasets:
        print(f"\n>>> Running Evaluation on: {disp_name} (TASK 4.2 & 4.3) <<<")
        df_raw = loader.load_builtin_dataset(ds_name)
        X_raw, y_raw = loader.split_features_target(df_raw, target_column=target_col)
        X_clean, y_clean = preprocessor.fit_transform(X_raw, y_raw)
        n_samples = len(y_clean)

        # -------------------------------------------------------------
        # TASK 4.2: Retraining on D_0 (noisy) vs D_fixed (corrected)
        # -------------------------------------------------------------
        # Inject 10% synthetic noise to create D_0
        _, _, y_noisy, error_mask, _ = create_corrupted_benchmark(
            X=X_clean,
            y=y_clean,
            metadata={"dataset_name": ds_name},
            noise_rate=0.10,
            seed=42,
        )

        # Build LabelLens priority ranking on D_0
        oof_est = OutOfFoldEstimator(n_splits=3, random_state=42)
        oof_probs, all_oof = oof_est.compute_oof_probabilities(X_clean, y_noisy)
        sig_ext = SignalExtractor(random_state=42)
        signals = sig_ext.extract_all_signals(X_clean, y_noisy, oof_probs, all_oof)

        benefit_model = ExpectedBenefitModel()
        benefits = benefit_model.compute_expected_benefit(X_clean, y_noisy, oof_probs, signals)
        cost_est = ReviewCostEstimator()
        costs = cost_est.compute_cost(X_clean, y_noisy)

        priority_engine = PriorityRankingEngine()
        ranked_queue = priority_engine.rank(
            signal_a=signals["signal_a"],
            signal_b=signals["signal_b"],
            signal_c=signals["signal_c"],
            signal_d=signals["signal_d"],
            expected_benefit=benefits,
            review_cost=costs,
            sample_index=np.arange(n_samples),
            observed_label=y_noisy,
        )

        # Sarthak's TASK 4.1: Correct top 10% review queue to create D_fixed
        n_review_10 = int(round(n_samples * 0.10))
        top_indices = ranked_queue["sample_index"].iloc[:n_review_10].to_numpy()

        vm = DatasetVersionManager()
        vm.register_version("D_0", X_clean, y_noisy)
        corrections = {idx: int(y_clean[idx]) for idx in top_indices if y_noisy[idx] != y_clean[idx]}
        d_fixed = vm.apply_corrections("D_0", "D_fixed", corrections, audit_note=f"Corrected top {n_review_10} priority samples")

        # TASK 4.2 Retraining evaluation: D_0 vs D_fixed
        sum_df, det_df = retrainer.compare_datasets(
            X_before=X_clean,
            y_before=y_noisy,
            X_after=X_clean,
            y_after=d_fixed["y"],
            dataset_name=disp_name,
        )
        all_task42_summaries.append(sum_df)

        print(f"\n[TASK 4.2 Retraining Report — {disp_name}]")
        print(sum_df[["dataset", "model", "before_f1", "after_f1", "delta_f1", "before_accuracy", "after_accuracy", "delta_accuracy"]].to_string(index=False))

        # -------------------------------------------------------------
        # TASK 4.3: Priority vs Random Benchmark Simulation
        # -------------------------------------------------------------
        def priority_fn(X_curr, y_curr):
            oof_p, oof_all = oof_est.compute_oof_probabilities(X_curr, y_curr)
            sigs = sig_ext.extract_all_signals(X_curr, y_curr, oof_p, oof_all)
            b = benefit_model.compute_expected_benefit(X_curr, y_curr, oof_p, sigs)
            c = cost_est.compute_cost(X_curr, y_curr)
            return priority_engine.rank(
                sigs["signal_a"], sigs["signal_b"], sigs["signal_c"], sigs["signal_d"],
                b, c, sample_index=np.arange(len(y_curr)), observed_label=y_curr
            )

        proof_engine = BenchmarkProofEngine(random_state=42, n_folds=3)
        all_sim_df, recovery_sum_df = proof_engine.run_multi_noise_benchmark(
            X_clean=X_clean,
            y_clean=y_clean,
            priority_rank_fn=priority_fn,
            noise_rates=[0.05, 0.10, 0.20],
            budgets=[0.05, 0.10, 0.20],
            dataset_name=disp_name,
        )
        all_task43_summaries.append(recovery_sum_df)

        print(f"\n[TASK 4.3 Benchmark Proof — {disp_name}]")
        print(recovery_sum_df[["noise_rate", "review_budget", "baseline_f1", "random_f1", "labellens_f1", "f1_advantage", "errors_labellens", "errors_random"]].to_string(index=False))

        # Generate plots
        sim_10pct = all_sim_df[all_sim_df["noise_rate"] == 0.10]
        curve_file = out_path / f"{ds_name}_recovery_curve.png"
        visualizer.plot_recovery_curves(sim_10pct, save_path=curve_file, title_suffix=f"({disp_name} - 10% Noise)")

        bar_file = out_path / f"{ds_name}_multi_noise_comparison.png"
        visualizer.plot_multi_noise_comparison(recovery_sum_df, save_path=bar_file)

    final_task42_df = pd.concat(all_task42_summaries, ignore_index=True)
    final_task43_df = pd.concat(all_task43_summaries, ignore_index=True)

    final_task42_df.to_csv(out_path / "task4_2_retraining_results.csv", index=False)
    final_task43_df.to_csv(out_path / "task4_3_benchmark_proof_results.csv", index=False)

    print("\n=================================================================")
    print("                    FINAL TASK 4.2 SUMMARY TABLE                 ")
    print("=================================================================")
    print(final_task42_df[["dataset", "model", "before_f1", "after_f1", "delta_f1", "delta_accuracy"]].to_string(index=False))

    print("\n=================================================================")
    print("                    FINAL TASK 4.3 SUMMARY TABLE                 ")
    print("=================================================================")
    print(final_task43_df[["dataset", "noise_rate", "review_budget", "random_f1", "labellens_f1", "f1_advantage"]].to_string(index=False))


if __name__ == "__main__":
    run_full_week4_benchmarks()
