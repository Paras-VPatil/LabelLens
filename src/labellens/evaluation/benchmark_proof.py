"""
Benchmark Proof of Concept Engine (Owner: Samruddhi).
TASK 4.3: Compares Priority Ranking vs Random Review under fixed human review budgets (5%, 10%, 20%)
across synthetic noise levels (5%, 10%, 20%).
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from labellens.evaluation.retrainer import DownstreamRetrainer
from labellens.synthetic.noise_generator import create_corrupted_benchmark


class BenchmarkProofEngine:
    """
    Simulates realistic human-in-the-loop review comparing Priority vs Random review under strict budgets.
    
    Validates:
        - Downstream recovery deltas (Delta F1, Delta Accuracy)
        - Precision@K and Recall@K of error identification
        - Multi-noise level robustness (5%, 10%, 20% label noise)
    """

    def __init__(
        self,
        random_state: int = 42,
        model_name: str = "xgboost",
        n_folds: int = 5,
    ):
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)
        self.model_name = model_name
        self.retrainer = DownstreamRetrainer(
            random_state=random_state, n_folds=n_folds, model_names=[model_name]
        )

    def calculate_precision_recall_at_k(
        self,
        ranked_indices: np.ndarray,
        error_mask: np.ndarray,
        k_values: Optional[List[int]] = None,
        budgets: Optional[List[float]] = None,
    ) -> pd.DataFrame:
        """
        Compute Precision@K and Recall@K for error identification.
        """
        n_samples = len(error_mask)
        total_errors = int(np.sum(error_mask))
        if total_errors == 0:
            raise ValueError("error_mask must contain at least one true error.")

        if k_values is None:
            if budgets is not None:
                k_values = [max(1, int(round(n_samples * b))) for b in budgets]
            else:
                k_values = [max(1, int(round(n_samples * b))) for b in [0.05, 0.10, 0.20]]

        records = []
        for k in k_values:
            k = min(k, n_samples)
            top_k_indices = ranked_indices[:k]
            true_positives = int(np.sum(error_mask[top_k_indices]))
            precision = true_positives / k if k > 0 else 0.0
            recall = true_positives / total_errors if total_errors > 0 else 0.0
            records.append(
                {
                    "k": k,
                    "budget_pct": k / n_samples,
                    "true_positives": true_positives,
                    "total_errors": total_errors,
                    "precision_at_k": precision,
                    "recall_at_k": recall,
                }
            )

        return pd.DataFrame(records)

    def run_budget_simulation(
        self,
        X_train: np.ndarray,
        y_train_noisy: np.ndarray,
        y_train_clean: np.ndarray,
        priority_ranked_indices: np.ndarray,
        X_test: Optional[np.ndarray] = None,
        y_test_clean: Optional[np.ndarray] = None,
        budgets: List[float] = [0.05, 0.10, 0.20],
    ) -> pd.DataFrame:
        """
        Run comparative experiment: Priority vs Random Review across budget increments (5%, 10%, 20%).

        Args:
            X_train: Training feature matrix.
            y_train_noisy: Observed corrupted training labels.
            y_train_clean: Ground truth clean training labels.
            priority_ranked_indices: Sample indices ranked descending by Priority score.
            X_test: Optional clean test features.
            y_test_clean: Optional clean test labels.
            budgets: List of review budget fractions (default: [0.05, 0.10, 0.20]).

        Returns:
            DataFrame comparing 'Priority Ranking (LabelLens)', 'Random Review', and 'Oracle'.
        """
        n_samples = len(y_train_noisy)
        records = []

        # Baseline: 0% review (fully noisy)
        base_res = self.retrainer.evaluate_single_model(
            self.model_name, X_train, y_train_noisy, X_test, y_test_clean
        )
        base_f1 = base_res["f1_macro"]
        base_acc = base_res["accuracy"]

        records.append(
            {
                "budget_pct": 0.0,
                "strategy": "No Review (Baseline)",
                "accuracy": base_res["accuracy"],
                "f1_macro": base_res["f1_macro"],
                "balanced_acc": base_res["balanced_acc"],
                "f1_recovery": 0.0,
                "accuracy_recovery": 0.0,
                "errors_corrected": 0,
            }
        )

        for b in budgets:
            n_review = max(1, int(np.round(n_samples * b)))

            # --- Strategy 1: Priority Ranking Review (LabelLens) ---
            priority_indices = priority_ranked_indices[:n_review]
            y_priority_corrected = y_train_noisy.copy()
            y_priority_corrected[priority_indices] = y_train_clean[priority_indices]

            n_corr_priority = int(
                np.sum(y_train_noisy[priority_indices] != y_train_clean[priority_indices])
            )

            p_res = self.retrainer.evaluate_single_model(
                self.model_name, X_train, y_priority_corrected, X_test, y_test_clean
            )
            records.append(
                {
                    "budget_pct": b,
                    "strategy": "Priority Ranking (LabelLens)",
                    "accuracy": p_res["accuracy"],
                    "f1_macro": p_res["f1_macro"],
                    "balanced_acc": p_res["balanced_acc"],
                    "f1_recovery": p_res["f1_macro"] - base_f1,
                    "accuracy_recovery": p_res["accuracy"] - base_acc,
                    "errors_corrected": n_corr_priority,
                }
            )

            # --- Strategy 2: Random Review ---
            random_indices = self.rng.choice(n_samples, size=n_review, replace=False)
            y_random_corrected = y_train_noisy.copy()
            y_random_corrected[random_indices] = y_train_clean[random_indices]

            n_corr_random = int(
                np.sum(y_train_noisy[random_indices] != y_train_clean[random_indices])
            )

            r_res = self.retrainer.evaluate_single_model(
                self.model_name, X_train, y_random_corrected, X_test, y_test_clean
            )
            records.append(
                {
                    "budget_pct": b,
                    "strategy": "Random Review",
                    "accuracy": r_res["accuracy"],
                    "f1_macro": r_res["f1_macro"],
                    "balanced_acc": r_res["balanced_acc"],
                    "f1_recovery": r_res["f1_macro"] - base_f1,
                    "accuracy_recovery": r_res["accuracy"] - base_acc,
                    "errors_corrected": n_corr_random,
                }
            )

        # Upper bound: 100% clean
        clean_res = self.retrainer.evaluate_single_model(
            self.model_name, X_train, y_train_clean, X_test, y_test_clean
        )
        records.append(
            {
                "budget_pct": 1.0,
                "strategy": "Oracle (100% Clean Ground Truth)",
                "accuracy": clean_res["accuracy"],
                "f1_macro": clean_res["f1_macro"],
                "balanced_acc": clean_res["balanced_acc"],
                "f1_recovery": clean_res["f1_macro"] - base_f1,
                "accuracy_recovery": clean_res["accuracy"] - base_acc,
                "errors_corrected": int(np.sum(y_train_noisy != y_train_clean)),
            }
        )

        return pd.DataFrame(records)

    def run_multi_noise_benchmark(
        self,
        X_clean: np.ndarray,
        y_clean: np.ndarray,
        priority_rank_fn: Any,
        noise_rates: List[float] = [0.05, 0.10, 0.20],
        budgets: List[float] = [0.05, 0.10, 0.20],
        dataset_name: str = "Benchmark",
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        TASK 4.3 Step 7: Repeat Priority vs Random across noise levels (5%, 10%, 20%).

        Returns:
            all_simulations_df: DataFrame with all simulation runs.
            recovery_summary_df: Formatted comparison table of LabelLens vs Random F1.
        """
        all_records = []
        summary_records = []

        for noise_rate in noise_rates:
            # Generate synthetic noise benchmark
            _, _, y_corrupted, error_mask, _ = create_corrupted_benchmark(
                X=X_clean,
                y=y_clean,
                metadata={"dataset_name": dataset_name},
                noise_rate=noise_rate,
                seed=self.random_state,
            )

            # Get Priority ranking from priority function
            ranked_df = priority_rank_fn(X_clean, y_corrupted)
            if isinstance(ranked_df, pd.DataFrame):
                ranked_indices = ranked_df["sample_index"].to_numpy()
            else:
                ranked_indices = np.asarray(ranked_df)

            sim_df = self.run_budget_simulation(
                X_train=X_clean,
                y_train_noisy=y_corrupted,
                y_train_clean=y_clean,
                priority_ranked_indices=ranked_indices,
                budgets=budgets,
            )
            sim_df["noise_rate"] = noise_rate
            sim_df["dataset"] = dataset_name
            all_records.append(sim_df)

            # Summary comparison table for this noise level
            base_f1 = sim_df[sim_df["strategy"] == "No Review (Baseline)"]["f1_macro"].values[0]
            for b in budgets:
                p_row = sim_df[
                    (sim_df["strategy"] == "Priority Ranking (LabelLens)")
                    & (np.isclose(sim_df["budget_pct"], b))
                ].iloc[0]
                r_row = sim_df[
                    (sim_df["strategy"] == "Random Review")
                    & (np.isclose(sim_df["budget_pct"], b))
                ].iloc[0]

                summary_records.append(
                    {
                        "dataset": dataset_name,
                        "noise_rate": f"{int(noise_rate * 100)}%",
                        "review_budget": f"{int(b * 100)}%",
                        "baseline_f1": round(base_f1, 4),
                        "random_f1": round(r_row["f1_macro"], 4),
                        "labellens_f1": round(p_row["f1_macro"], 4),
                        "f1_advantage": round(p_row["f1_macro"] - r_row["f1_macro"], 4),
                        "errors_labellens": p_row["errors_corrected"],
                        "errors_random": r_row["errors_corrected"],
                    }
                )

        all_sim_df = pd.concat(all_records, ignore_index=True)
        summary_df = pd.DataFrame(summary_records)
        return all_sim_df, summary_df
