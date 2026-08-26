"""
Data Loader supporting CSV, Parquet, and in-memory tabular representations.
"""

from pathlib import Path
from typing import Union, Tuple, Optional
import pandas as pd


class DataLoader:
    """Robust tabular data ingestion engine."""

    BENCHMARK_DATASETS = ["breast_cancer", "wine", "adult"]

    def __init__(self, target_column: Optional[str] = None):
        self.target_column = target_column

    def load(
        self,
        file_path: Union[str, Path],
        na_values: Optional[Union[str, list]] = None,
        sep: str = ",",
        header: Optional[Union[int, str]] = "infer",
        names: Optional[list] = None,
    ) -> pd.DataFrame:
        """Load tabular data from CSV or Parquet format."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found at: {path}")

        if path.suffix.lower() == ".csv" or path.suffix.lower() == ".data":
            return pd.read_csv(
                path,
                na_values=na_values or ["?", " ?", "nan", "NaN", "null"],
                skipinitialspace=True,
                sep=sep,
                header=header,
                names=names,
            )
        elif path.suffix.lower() in [".parquet", ".pq"]:
            return pd.read_parquet(path)
        else:
            raise ValueError(f"Unsupported file format: {path.suffix}. Expected .csv, .data, or .parquet")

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
        else:
            raise ValueError(f"Unknown benchmark dataset: '{name}'. Supported: {self.BENCHMARK_DATASETS}")

    def split_features_target(
        self, df: pd.DataFrame, target_column: Optional[str] = None
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Split dataframe into feature matrix X and target vector y."""
        target_col = target_column or self.target_column
        if target_col is None:
            # Default fallback target logic
            if "target" in df.columns:
                target_col = "target"
            elif "income" in df.columns:
                target_col = "income"
            elif "diagnosis" in df.columns:
                target_col = "diagnosis"
            else:
                target_col = df.columns[-1]

        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in dataframe.")

        X = df.drop(columns=[target_col]).copy()
        y = df[target_col].copy()
        return X, y

