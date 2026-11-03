"""
Regression Error Detection Signals.
Provides residual-based, neighborhood divergence, and ensemble variance signals
for continuous regression label noise detection.
"""

from typing import Dict, Any, Tuple, List, Optional
import numpy as np
from sklearn.neighbors import NearestNeighbors
from scipy.stats import rankdata

from labellens.signals.signal_d_outlierness import OutliernessSignal


class RegressionSignalExtractor:
    """Extracts error detection signals for continuous regression targets."""

    def __init__(self, n_neighbors: int = 5, random_state: int = 42):
        self.n_neighbors = n_neighbors
        self.random_state = random_state
        self.signal_d_extractor = OutliernessSignal(random_state=random_state)
        self.latest_explanations: List[Dict[str, Any]] = []

    def compute_residual_signal(
        self,
        y: np.ndarray,
        oof_preds: np.ndarray
    ) -> Tuple[np.ndarray, List[str]]:
        """Signal A (Regression): Normalized prediction absolute error."""
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        p_arr = np.asarray(oof_preds, dtype=np.float64).ravel()
        residuals = np.abs(y_arr - p_arr)

        n = len(residuals)
        if n <= 1:
            return np.zeros(n), ["No variation possible."]

        # Percentile rank scaling to [0, 1]
        ranks = rankdata(residuals, method="average")
        s_a = (ranks - 1.0) / max(n - 1, 1)

        explanations = []
        for i in range(n):
            explanations.append(
                f"Observed y={y_arr[i]:.3f} vs predicted y_pred={p_arr[i]:.3f} "
                f"(error={residuals[i]:.3f}, percentile={s_a[i]*100:.1f}%)"
            )
        return s_a, explanations

    def compute_neighborhood_signal(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> Tuple[np.ndarray, List[str]]:
        """Signal B (Regression): Target divergence from k-nearest feature neighbors."""
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        n = len(y_arr)
        k = min(self.n_neighbors + 1, n)

        if k <= 1:
            return np.zeros(n), ["Insufficient samples for neighborhood analysis."]

        nn = NearestNeighbors(n_neighbors=k, algorithm="auto").fit(X)
        _, indices = nn.kneighbors(X)

        divergences = np.zeros(n, dtype=np.float64)
        explanations = []

        for i in range(n):
            neighbor_idxs = [idx for idx in indices[i] if idx != i][:self.n_neighbors]
            if neighbor_idxs:
                local_mean = np.mean(y_arr[neighbor_idxs])
                div = abs(y_arr[i] - local_mean)
                divergences[i] = div
                explanations.append(
                    f"Diverges from {len(neighbor_idxs)} nearest neighbors (local mean={local_mean:.3f}, diff={div:.3f})"
                )
            else:
                divergences[i] = 0.0
                explanations.append("Isolated point with no neighbors.")

        ranks = rankdata(divergences, method="average")
        s_b = (ranks - 1.0) / max(n - 1, 1)
        return s_b, explanations

    def compute_ensemble_signal(
        self,
        all_model_oof: Dict[str, np.ndarray]
    ) -> Tuple[np.ndarray, List[str]]:
        """Signal C (Regression): Standard deviation across baseline model predictions."""
        preds_list = [np.asarray(arr).ravel() for arr in all_model_oof.values()]
        if not preds_list:
            n = 0
            return np.empty(0), []

        n = len(preds_list[0])
        stacked = np.column_stack(preds_list)
        stds = np.std(stacked, axis=1)

        if n <= 1 or np.allclose(stds.max(), stds.min()):
            return np.zeros(n), [f"Model std={s:.3f}" for s in stds]

        ranks = rankdata(stds, method="average")
        s_c = (ranks - 1.0) / max(n - 1, 1)

        explanations = [
            f"Regressors disagree (std={stds[i]:.3f}, percentile={s_c[i]*100:.1f}%)"
            for i in range(n)
        ]
        return s_c, explanations

    def compute_conflict_signal(
        self,
        X: np.ndarray,
        y: np.ndarray,
        tolerance: float = 1e-4
    ) -> Tuple[np.ndarray, List[str]]:
        """Signal E (Regression): Duplicate feature conflict detection."""
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        n = len(y_arr)
        s_e = np.zeros(n, dtype=np.float64)
        explanations = ["No duplicate feature conflict detected."] * n

        if n <= 1:
            return s_e, explanations

        # Round X slightly to group exact duplicates
        X_rounded = np.round(X, decimals=6)
        unique_rows, inverse_indices = np.unique(X_rounded, axis=0, return_inverse=True)

        for group_idx in range(len(unique_rows)):
            member_indices = np.where(inverse_indices == group_idx)[0]
            if len(member_indices) > 1:
                group_y = y_arr[member_indices]
                y_span = group_y.max() - group_y.min()
                if y_span > tolerance:
                    # Contradictory targets on identical features
                    for idx in member_indices:
                        dev = abs(y_arr[idx] - np.median(group_y))
                        s_e[idx] = min(1.0, 0.5 + 0.5 * (dev / max(y_span, 1e-6)))
                        explanations[idx] = (
                            f"Exact feature duplicate group of {len(member_indices)} records has conflicting targets "
                            f"(range [{group_y.min():.2f}, {group_y.max():.2f}])"
                        )

        return s_e, explanations

    def extract_all_signals(
        self,
        X: np.ndarray,
        y: np.ndarray,
        oof_preds: np.ndarray,
        all_model_oof: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        """Extract all regression signals A, B, C, D, E."""
        s_a, expl_a = self.compute_residual_signal(y=y, oof_preds=oof_preds)
        s_b, expl_b = self.compute_neighborhood_signal(X=X, y=y)
        s_c, expl_c = self.compute_ensemble_signal(all_model_oof=all_model_oof)
        s_d = self.signal_d_extractor.compute(X=X)
        s_e, expl_e = self.compute_conflict_signal(X=X, y=y)

        # Build composite explanations per row
        n = len(y)
        self.latest_explanations = []
        for i in range(n):
            scores = {"signal_a": s_a[i], "signal_b": s_b[i], "signal_c": s_c[i], "signal_d": s_d[i], "signal_e": s_e[i]}
            top_signal = max(scores, key=scores.get)
            if top_signal == "signal_e" and s_e[i] > 0.4:
                expl = expl_e[i]
            elif top_signal == "signal_a":
                expl = expl_a[i]
            elif top_signal == "signal_b":
                expl = expl_b[i]
            elif top_signal == "signal_c":
                expl = expl_c[i]
            else:
                expl = f"Feature outlier: anomalous multivariate feature configuration ({s_d[i]*100:.1f}th percentile)"

            self.latest_explanations.append({
                "index": i,
                "top_signal": top_signal,
                "top_signal_score": float(scores[top_signal]),
                "explanation": expl,
                "signal_scores": {k: float(v) for k, v in scores.items()}
            })

        return {
            "signal_a": s_a,
            "signal_b": s_b,
            "signal_c": s_c,
            "signal_d": s_d,
            "signal_e": s_e,
        }

