"""
Signal E: Duplicate & Near-Duplicate Conflicting Label Detector.
Detects samples with identical or near-identical features that carry contradictory class labels.
One of the most pervasive real-world labeling errors.
"""

from typing import Optional, Dict, List, Tuple, Any
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from labellens.signals.base import BaseSignal


class ConflictingLabelSignal(BaseSignal):
    """
    Signal E detects duplicate and near-duplicate feature instances that have contradictory labels.
    
    Scores:
        S_i in [0, 1] where 1.0 represents an exact identical duplicate with opposite label,
        scaling down smoothly as feature distance increases.
    """

    def __init__(
        self,
        exact_duplicate_weight: float = 1.0,
        near_duplicate_threshold: float = 0.08,
        k_neighbors: int = 5,
        decay_sigma: float = 0.05,
    ):
        """
        Args:
            exact_duplicate_weight: Score assigned to exact feature duplicates with conflicting labels.
            near_duplicate_threshold: Maximum normalized distance to consider samples near-duplicates.
            k_neighbors: Number of nearest neighbors to inspect for conflicts.
            decay_sigma: Bandwidth parameter for distance exponential decay.
        """
        self.exact_weight = exact_duplicate_weight
        self.near_threshold = near_duplicate_threshold
        self.k_neighbors = k_neighbors
        self.decay_sigma = decay_sigma

    @property
    def name(self) -> str:
        return "signal_e"

    def compute(self, X: np.ndarray, y: np.ndarray, **kwargs) -> np.ndarray:
        """
        Compute conflicting label error signal scores S_i in [0, 1]^N.
        
        Args:
            X: Feature matrix of shape (N, D).
            y: Observed class labels of shape (N,).
            
        Returns:
            np.ndarray of shape (N,) containing conflict scores in [0, 1].
        """
        scores, _ = self.compute_with_explanations(X, y)
        return scores

    def compute_with_explanations(
        self, X: np.ndarray, y: np.ndarray
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """
        Compute conflict scores and attach detailed per-sample conflict explanations.
        """
        n_samples = len(X)
        scores = np.zeros(n_samples, dtype=float)
        explanations: List[Dict[str, Any]] = [
            {"has_conflict": False, "conflict_type": "none", "details": ""}
            for _ in range(n_samples)
        ]

        if n_samples < 2:
            return scores, explanations

        # Standardize features for invariant distance metrics
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # 1. Exact Duplicate Detection using hash grouping
        # Round to 5 decimal places to catch floating-point identical matches
        rounded_keys = [tuple(np.round(row, decimals=5)) for row in X_scaled]
        groups: Dict[tuple, List[int]] = {}
        for idx, key in enumerate(rounded_keys):
            groups.setdefault(key, []).append(idx)

        for key, indices in groups.items():
            if len(indices) > 1:
                group_labels = [y[i] for i in indices]
                # Check for label discordance in exact duplicates
                unique_labels, counts = np.unique(group_labels, return_counts=True)
                if len(unique_labels) > 1:
                    is_tied = (len(counts) > 1 and counts[0] == counts[1])
                    majority_label = unique_labels[np.argmax(counts)]
                    for idx in indices:
                        if is_tied or y[idx] != majority_label:
                            # Direct conflicting duplicate
                            scores[idx] = max(scores[idx], self.exact_weight)
                            peer_candidates = [i for i in indices if i != idx and y[i] != y[idx]]
                            peer_idx = peer_candidates[0] if peer_candidates else indices[0]
                            explanations[idx] = {
                                "has_conflict": True,
                                "conflict_type": "exact",
                                "conflict_peer": int(peer_idx),
                                "peer_label": str(y[peer_idx]),
                                "distance": 0.0,
                                "details": (
                                    f"Exact duplicate of sample #{peer_idx} with contradictory label "
                                    f"(given: {y[idx]}, conflicting peer: {y[peer_idx]})."
                                ),
                            }
                        else:
                            # Majority samples in a non-tied split group
                            minority_count = len(indices) - max(counts)
                            split_score = 0.5 * (minority_count / len(indices))
                            scores[idx] = max(scores[idx], split_score)
                            explanations[idx] = {
                                "has_conflict": True,
                                "conflict_type": "exact_split",
                                "details": f"Sample belongs to an exact duplicate cluster with conflicting labels.",
                            }

        # 2. Near-Duplicate Detection using Nearest Neighbors
        k = min(self.k_neighbors + 1, n_samples)
        nbrs = NearestNeighbors(n_neighbors=k, metric="euclidean", n_jobs=1)
        nbrs.fit(X_scaled)
        distances, indices = nbrs.kneighbors(X_scaled)

        for i in range(n_samples):
            # Skip self (index 0, dist 0)
            for neighbor_rank in range(1, k):
                dist = distances[i, neighbor_rank]
                j = indices[i, neighbor_rank]

                # Stop if beyond threshold
                if dist > self.near_threshold:
                    break

                # Check if labels conflict
                if y[i] != y[j]:
                    # Conflict penalty inversely proportional to distance
                    conflict_strength = np.exp(-(dist ** 2) / (2 * (self.decay_sigma ** 2)))
                    if conflict_strength > scores[i]:
                        scores[i] = float(conflict_strength)
                        if not explanations[i]["has_conflict"]:
                            explanations[i] = {
                                "has_conflict": True,
                                "conflict_type": "near",
                                "conflict_peer": int(j),
                                "peer_label": str(y[j]),
                                "distance": round(float(dist), 4),
                                "details": (
                                    f"Near-duplicate of sample #{j} (dist={dist:.4f}) with conflicting label "
                                    f"(given: {y[i]}, neighbor: {y[j]})."
                                ),
                            }

        # Ensure bounds [0, 1]
        scores = np.clip(scores, 0.0, 1.0)
        return scores, explanations
