"""
Data Loader supporting CSV, TSV, JSON, JSONL, Parquet, and in-memory tabular representations.
Backed by pluggable DataAdapters.
"""

from pathlib import Path
from typing import Union, Tuple, Optional
import pandas as pd
from labellens.data.adapters.registry import registry


class DataLoader:
    """Robust tabular data ingestion engine."""

    BENCHMARK_DATASETS = ["breast_cancer", "wine", "adult", "digits", "iris"]

    def __init__(self, target_column: Optional[str] = None):
        self.target_column = target_column

    def load(
        self,
        file_path: Union[str, Path],
        na_values: Optional[Union[str, list]] = None,
        sep: Optional[str] = None,
        header: Optional[Union[int, str]] = "infer",
        names: Optional[list] = None,
        **kwargs
    ) -> pd.DataFrame:
        """Load tabular data using matching format adapter."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found at: {path}")

        adapter = registry.get_adapter(path)
        load_kwargs = dict(kwargs)
        if sep is not None:
            load_kwargs["sep"] = sep
        if header != "infer":
            load_kwargs["header"] = header
        if names is not None:
            load_kwargs["names"] = names
        if na_values is not None:
            load_kwargs["na_values"] = na_values

        return adapter.load(path, **load_kwargs)

    def load_builtin_dataset(self, name: str) -> pd.DataFrame:
        """Load standard benchmark dataset (breast_cancer, wine, adult)."""
        name_clean = name.lower().strip()
        if name_clean == "breast_cancer":
            from sklearn.datasets import load_breast_cancer
            cancer = load_breast_cancer()
            df = pd.DataFrame(cancer.data, columns=cancer.feature_names)
            df["target"] = cancer.target
            return df
        elif name_clean == "wine":
            from sklearn.datasets import load_wine
            wine = load_wine()
            df = pd.DataFrame(wine.data, columns=wine.feature_names)
            df["target"] = wine.target
            return df
        elif name_clean == "adult":
            adult_cols = [
                "age", "workclass", "fnlwgt", "education", "education-num",
                "marital-status", "occupation", "relationship", "race", "sex",
                "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"
            ]
            raw_path = Path(__file__).resolve().parents[3] / "data" / "raw" / "adult" / "adult.data"
            if not raw_path.exists():
                raw_path = Path("data/raw/adult/adult.data")
            if not raw_path.exists():
                root_zip = Path(__file__).resolve().parents[3] / "adult.zip"
                if not root_zip.exists():
                    root_zip = Path("adult.zip")
                if root_zip.exists():
                    import zipfile
                    dest = raw_path.parent
                    dest.mkdir(parents=True, exist_ok=True)
                    with zipfile.ZipFile(root_zip, "r") as z:
                        z.extractall(dest)
            return pd.read_csv(
                raw_path,
                header=None,
                names=adult_cols,
                skipinitialspace=True,
                na_values=["?", " ?"],
                engine="python",
            )
        elif name_clean == "digits":
            from sklearn.datasets import load_digits
            digits = load_digits()
            df = pd.DataFrame(digits.data, columns=[f"pixel_{i}" for i in range(digits.data.shape[1])])
            df["target"] = digits.target
            return df
        elif name_clean == "iris":
            from sklearn.datasets import load_iris
            iris = load_iris()
            df = pd.DataFrame(iris.data, columns=iris.feature_names)
            df["target"] = iris.target
            return df
        else:
            raise ValueError(f"Unknown benchmark dataset: '{name}'. Supported: {self.BENCHMARK_DATASETS}")

    def split_features_target(
        self, df: pd.DataFrame, target_column: Optional[str] = None
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Split dataframe into feature matrix X and target vector y."""
        target_col = target_column or self.target_column
        if target_col is None:
            # Common canonical target names
            common_targets = [
                "target", "label", "class", "diagnosis", "income",
                "churn", "status", "outcome", "y", "response", "category"
            ]
            for candidate in common_targets:
                if candidate in df.columns:
                    target_col = candidate
                    break

            if target_col is None:
                import re
                date_id_pattern = re.compile(r"(date|time|timestamp|id|uuid|guid|row|index)", re.IGNORECASE)
                candidates = [c for c in df.columns if not date_id_pattern.search(str(c))]
                suitable = [c for c in candidates if 2 <= df[c].nunique(dropna=False) <= 20]
                if suitable:
                    target_col = suitable[-1]
                elif candidates:
                    target_col = candidates[-1]
                else:
                    target_col = df.columns[-1]

        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in dataframe.")

        X = df.drop(columns=[target_col]).copy()
        y = df[target_col].copy()
        return X, y
