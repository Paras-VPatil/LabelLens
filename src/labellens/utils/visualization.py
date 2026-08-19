"""
Plotting and diagnostic visualization helpers.
"""

from typing import Dict, Optional
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd


def plot_signal_distributions(
    signals_df: pd.DataFrame, save_path: Optional[str] = None
) -> None:
    """Plot distribution histograms of all normalized signals."""
    plt.figure(figsize=(10, 6))
    for col in signals_df.columns:
        sns.kdeplot(signals_df[col], label=col, fill=True, alpha=0.3)

    plt.title("Signal Score Distributions S_i in [0, 1]")
    plt.xlabel("Score")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()
