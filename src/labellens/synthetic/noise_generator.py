"""
Label Noise Injector for creating controlled corrupted benchmark datasets.
"""

from typing import Tuple
import numpy as np


class LabelNoiseInjector:
    """Injects controlled synthetic label noise into clean datasets."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)

    def inject_uniform_noise(
        self, y: np.ndarray, noise_rate: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Inject uniform random label flips.

        Args:
            y: True label vector of shape (N,).
            noise_rate: Proportion of labels to corrupt (e.g. 0.05, 0.10, 0.20).

        Returns:
            y_corrupted: Corrupted label vector.
            noise_mask: Boolean array where True indicates artificially flipped label.
        """
        y_noisy = y.copy()
        n_samples = len(y)
        unique_classes = np.unique(y)
        n_classes = len(unique_classes)

        if n_classes < 2:
            raise ValueError("Dataset must have at least 2 distinct classes to inject noise.")

        n_to_flip = int(np.round(n_samples * noise_rate))
        flip_indices = self.rng.choice(n_samples, size=n_to_flip, replace=False)

        noise_mask = np.zeros(n_samples, dtype=bool)

        for idx in flip_indices:
            orig_class = y[idx]
            other_classes = [c for c in unique_classes if c != orig_class]
            new_class = self.rng.choice(other_classes)
            y_noisy[idx] = new_class
            noise_mask[idx] = True

        return y_noisy, noise_mask
