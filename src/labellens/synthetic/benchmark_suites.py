"""
Benchmark Suite Generator for curating clean public datasets and generating multi-noise level suites (TASK-003).
"""

import json
from pathlib import Path
from typing import Dict, List, Any, Union, Tuple
import numpy as np
from sklearn.datasets import make_classification

from labellens.ingestion import DataLoader, ingest_dataset
from labellens.synthetic.noise_generator import LabelNoiseInjector, create_corrupted_benchmark


def save_benchmark_artifacts(
    X_benchmark: np.ndarray,
    y_clean: np.ndarray,
    y_corrupted: np.ndarray,
    error_mask: np.ndarray,
    manifest: Dict[str, Any],
    output_dir: Union[str, Path],
    overwrite: bool = False,
) -> Path:
    """Save benchmark numpy arrays and JSON manifest to disk.

    Directory structure:
        output_dir/
          X.npy
          y_clean.npy
          y_corrupted.npy
          error_mask.npy
          manifest.json
    """
    path = Path(output_dir)
    if path.exists() and any(path.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"Target output directory '{path}' already exists and contains files. "
                "Set overwrite=True to permit overwriting."
            )

    path.mkdir(parents=True, exist_ok=True)

    np.save(path / "X.npy", X_benchmark)
    np.save(path / "y_clean.npy", y_clean)
    np.save(path / "y_corrupted.npy", y_corrupted)
    np.save(path / "error_mask.npy", error_mask)

    manifest_path = path / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return path


def generate_dataset_benchmarks(
    dataset_name: str,
    noise_rates: Tuple[float, ...] = (0.05, 0.10, 0.20),
    seed: int = 42,
    base_dir: Union[str, Path] = "data/benchmarks",
    overwrite: bool = False,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]]:
    """Generate and persist benchmark datasets for Breast Cancer, Wine, or Adult Income.

    Args:
        dataset_name: Name of builtin dataset ('breast_cancer', 'wine', 'adult').
        noise_rates: Target noise rates (e.g. 0.05, 0.10, 0.20).
        seed: Random seed.
        base_dir: Base directory for persisting benchmarks.
        overwrite: Whether to overwrite existing directories.

    Returns:
        Dict mapping string noise rates to benchmark tuples (X_bm, y_clean, y_corrupted, error_mask, manifest).
    """
    loader = DataLoader()
    ds_name_clean = dataset_name.lower().strip()
    df = loader.load_builtin_dataset(ds_name_clean)

    target_col = "income" if ds_name_clean == "adult" else "target"
    X_clean, y_clean, metadata = ingest_dataset(df, target_column=target_col, dataset_name=ds_name_clean)

    results = {}

    for rate in noise_rates:
        X_bm, y_c, y_corr, mask, manifest = create_corrupted_benchmark(
            X=X_clean,
            y=y_clean,
            metadata=metadata,
            noise_rate=rate,
            seed=seed,
        )

        rate_folder = f"noise_{int(round(rate * 100)):02d}"
        output_dir = Path(base_dir) / ds_name_clean / rate_folder / f"seed_{seed}"

        save_benchmark_artifacts(
            X_benchmark=X_bm,
            y_clean=y_c,
            y_corrupted=y_corr,
            error_mask=mask,
            manifest=manifest,
            output_dir=output_dir,
            overwrite=overwrite,
        )

        rate_key = f"{rate:.2f}"
        results[rate_key] = (X_bm, y_c, y_corr, mask, manifest)

    return results


class BenchmarkSuiteGenerator:
    """Generates standardized benchmark testbeds with 5%, 10%, 20% label noise."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.injector = LabelNoiseInjector(random_state=random_state)

    def generate_synthetic_suite(
        self,
        n_samples: int = 1500,
        n_features: int = 20,
        n_classes: int = 2,
        noise_rates: List[float] = [0.05, 0.10, 0.20],
    ) -> Dict[str, Any]:
        """Create a synthetic dataset benchmark suite across multiple noise levels."""
        X, y_clean = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=int(n_features * 0.75),
            n_classes=n_classes,
            random_state=self.random_state,
        )

        suite = {
            "name": "synthetic_benchmark",
            "X": X,
            "y_clean": y_clean,
            "noise_levels": {},
        }

        metadata = {"dataset_name": "synthetic_benchmark"}

        for rate in noise_rates:
            X_bm, y_c, y_corr, mask, manifest = create_corrupted_benchmark(
                X, y_clean, metadata, rate, self.random_state
            )
            suite["noise_levels"][f"{int(rate * 100)}%"] = {
                "noise_rate": rate,
                "y_noisy": y_corr,
                "noise_mask": mask,
                "n_corrupted": int(mask.sum()),
                "manifest": manifest,
            }

        return suite
