"""
Visualization tools for generating empirical recovery curves and benchmark graphs (TASK 4.3 Step 8).
"""

from pathlib import Path
from typing import List, Optional, Union
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class RecoveryCurveVisualizer:
    """Plots F1, Accuracy, Precision@K, and Recall@K recovery curves under budget constraints."""

    def __init__(self, style: str = "seaborn-v0_8-whitegrid"):
        try:
            plt.style.use(style)
        except Exception:
            pass

    def plot_recovery_curves(
        self,
        simulation_results: pd.DataFrame,
        save_path: Optional[Union[str, Path]] = None,
        metric: str = "f1_macro",
        title_suffix: str = "",
    ) -> None:
        """
        Plot comparative recovery curve comparing strategies across review budgets (0% to 20%).
        """
        fig, ax = plt.subplots(figsize=(8, 5))

        strategies = simulation_results["strategy"].unique()
        colors = {
            "Priority Ranking (LabelLens)": "#1f77b4",
            "Random Review": "#ff7f0e",
            "No Review (Baseline)": "#d62728",
            "Oracle (100% Clean Ground Truth)": "#7f7f7f",
        }
        markers = {
            "Priority Ranking (LabelLens)": "o",
            "Random Review": "s",
            "No Review (Baseline)": "x",
            "Oracle (100% Clean Ground Truth)": "",
        }

        for strat in strategies:
            if "Oracle" in strat:
                val = simulation_results[
                    simulation_results["strategy"] == strat
                ][metric].values[0]
                ax.axhline(
                    y=val,
                    color=colors.get(strat, "gray"),
                    linestyle="--",
                    label=f"Oracle Upper Bound ({val:.3f})",
                    alpha=0.7,
                )
                continue

            subset = simulation_results[
                simulation_results["strategy"] == strat
            ].sort_values("budget_pct")

            ax.plot(
                subset["budget_pct"] * 100,
                subset[metric],
                marker=markers.get(strat, "o"),
                linewidth=2.5,
                color=colors.get(strat),
                label=strat,
            )

        ax.set_xlabel("Review Budget (% of Total Dataset)", fontsize=11, fontweight="bold")
        ax.set_ylabel(f"Downstream {metric.upper()}", fontsize=11, fontweight="bold")
        ax.set_title(
            f"F1 vs Review Budget: LabelLens Priority vs Random {title_suffix}".strip(),
            fontsize=12,
            fontweight="bold",
        )
        ax.set_xticks([0, 5, 10, 20])
        ax.set_xticklabels(["0%", "5%", "10%", "20%"])
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="lower right", frameon=True)
        fig.tight_layout()

        if save_path:
            p = Path(save_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(p, dpi=300, bbox_inches="tight")
            plt.close(fig)
        else:
            plt.show()

    def plot_multi_noise_comparison(
        self,
        multi_noise_summary_df: pd.DataFrame,
        save_path: Optional[Union[str, Path]] = None,
    ) -> None:
        """
        Plot grouped bar chart comparing Random vs LabelLens F1 across noise levels and budgets.
        """
        fig, ax = plt.subplots(figsize=(10, 5))

        df = multi_noise_summary_df.copy()
        df["group"] = df["noise_rate"] + " Noise | " + df["review_budget"] + " Budget"

        x = np.arange(len(df))
        width = 0.35

        rects1 = ax.bar(
            x - width / 2,
            df["random_f1"],
            width,
            label="Random Review",
            color="#ff7f0e",
            alpha=0.85,
        )
        rects2 = ax.bar(
            x + width / 2,
            df["labellens_f1"],
            width,
            label="LabelLens (Priority)",
            color="#1f77b4",
            alpha=0.95,
        )

        ax.set_ylabel("F1 Macro Score", fontsize=11, fontweight="bold")
        ax.set_title(
            "Downstream Recovery Comparison: LabelLens vs Random Review Across Noise Levels",
            fontsize=12,
            fontweight="bold",
        )
        ax.set_xticks(x)
        ax.set_xticklabels(df["group"], rotation=30, ha="right", fontsize=9)
        ax.legend(loc="lower right")
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        fig.tight_layout()

        if save_path:
            p = Path(save_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(p, dpi=300, bbox_inches="tight")
            plt.close(fig)
        else:
            plt.show()
