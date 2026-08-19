"""
Benchmark Proof of Concept Engine (Owner: Samruddhi).
Compares Priority Ranking vs Random Review under fixed human budgets (5%, 10%, 20%).
"""

from typing import Dict, List, Any
import numpy as np
import pandas as pd
from labellens.evaluation.retrainer import DownstreamRetrainer


class BenchmarkProofEngine:
    """Simulates realistic human-in-the-loop review comparing priority vs random review under strict budgets."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)
        self.retrainer = DownstreamRetrainer(random_state=random_state)

    def run_budget_simulation(
        self,
        X_train: np.ndarray,
        y_train_noisy: np.ndarray,
        y_train_clean: np.ndarray,
        X_test: np.ndarray,
        y_test_clean: np.ndarray,
        priority_ranked_indices: np.ndarray,
        budgets: List[float] = [0.05, 0.10, 0.20],
    ) -> pd.DataFrame:
        """Run full comparative experiment: Priority vs Random Review across budget increments."""
        n_samples = len(y_train_noisy)
        records = []

        # Baseline: 0% review (fully noisy)
        base_res = self.retrainer.evaluate_dataset(
            X_train, y_train_noisy, X_test, y_test_clean
        )
        records.append(
            {
                "budget_pct": 0.0,
                "strategy": "No Review (Baseline)",
                "accuracy": base_res["accuracy"],
                "f1_macro": base_res["f1_macro"],
                "balanced_acc": base_res["balanced_acc"],
                "errors_corrected": 0,
            }
        )

        for b in budgets:
            n_review = int(np.round(n_samples * b))

            # --- Strategy 1: Priority Ranking Review ---
            priority_indices = priority_ranked_indices[:n_review]
            y_priority_corrected = y_train_noisy.copy()
            y_priority_corrected[priority_indices] = y_train_clean[priority_indices]

            n_corr_priority = int(
                np.sum(y_train_noisy[priority_indices] != y_train_clean[priority_indices])
            )

            p_res = self.retrainer.evaluate_dataset(
                X_train, y_priority_corrected, X_test, y_test_clean
            )
            records.append(
                {
                    "budget_pct": b,
                    "strategy": "Priority Ranking (LabelLens)",
                    "accuracy": p_res["accuracy"],
                    "f1_macro": p_res["f1_macro"],
                    "balanced_acc": p_res["balanced_acc"],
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

            r_res = self.retrainer.evaluate_dataset(
                X_train, y_random_corrected, X_test, y_test_clean
            )
            records.append(
                {
                    "budget_pct": b,
                    "strategy": "Random Review",
                    "accuracy": r_res["accuracy"],
                    "f1_macro": r_res["f1_macro"],
                    "balanced_acc": r_res["balanced_acc"],
                    "errors_corrected": n_corr_random,
                }
            )

        # Upper bound: 100% clean
        clean_res = self.retrainer.evaluate_dataset(
            X_train, y_train_clean, X_test, y_test_clean
        )
        records.append(
            {
                "budget_pct": 1.0,
                "strategy": "Oracle (100% Clean Ground Truth)",
                "accuracy": clean_res["accuracy"],
                "f1_macro": clean_res["f1_macro"],
                "balanced_acc": clean_res["balanced_acc"],
                "errors_corrected": int(np.sum(y_train_noisy != y_train_clean)),
            }
        )

        return pd.DataFrame(records)
