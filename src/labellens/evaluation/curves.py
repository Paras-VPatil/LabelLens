"""
Visualization tools for generating empirical recovery curves.
"""

from pathlib import Path
from typing import Optional
import pandas as pd
import matplotlib.pyplot as plt


class RecoveryCurveVisualizer:
    """Plots F1 and Accuracy recovery curves under budget constraints."""

    def plot_recovery_curves(
        self,
        simulation_results: pd.DataFrame,
        save_path: Optional[str] = None,
        metric: str = "f1_macro",
    ) -> None:
        """Plot comparative recovery curve comparing strategies."""
        plt.figure(figsize=(9, 5))

        strategies = simulation_results["strategy"].unique()
        for strat in strategies:
            if strat == "Oracle (100% Clean Ground Truth)":
                val = simulation_results[
                    simulation_results["strategy"] == strat
                ][metric].values[0]
                plt.axhline(
                    y=val,
                    color="gray",
                    linestyle="--",
                    label=f"Oracle Upper Bound ({metric}={val:.3f})",
                )
                continue

            subset = simulation_results[
                simulation_results["strategy"] == strat
            ].sort_values("budget_pct")
            plt.plot(
                subset["budget_pct"] * 100,
                subset[metric],
                marker="o",
                linewidth=2,
                label=strat,
            )

        plt.xlabel("Human Review Budget (% of Dataset)", fontsize=11)
        plt.ylabel(f"Downstream Model {metric.upper()}", fontsize=11)
        plt.title(f"Empirical Label-Noise Recovery Curve ({metric.upper()})", fontsize=13)
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.legend()
        plt.tight_layout()

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300)
            plt.close()
        else:
            plt.show()
