"""
Text DataAdapter for raw text files (.txt) and NLP corpora.
"""

from pathlib import Path
from typing import Union, Optional, List, Dict, Any
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from labellens.data.adapters.base import BaseDataAdapter


class TextAdapter(BaseDataAdapter):
    """Adapter for raw text corpora and line-delimited text."""

    @property
    def name(self) -> str:
        return "text"

    @property
    def supported_extensions(self) -> List[str]:
        return [".txt"]

    def detect(self, file_path: Union[str, Path], file_bytes: Optional[bytes] = None) -> bool:
        path = Path(file_path)
        return path.suffix.lower() in self.supported_extensions

    def load(
        self,
        file_path: Union[str, Path],
        encoding: str = "utf-8",
        **kwargs
    ) -> pd.DataFrame:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        lines = []
        try:
            with open(path, "r", encoding=encoding, errors="replace") as f:
                lines = [line.strip() for line in f if line.strip()]
        except Exception:
            with open(path, "r", encoding="latin-1", errors="replace") as f:
                lines = [line.strip() for line in f if line.strip()]

        # Check if line contains a tab separator with label (e.g. "text\tlabel" or "label\ttext")
        if lines and "\t" in lines[0]:
            parts = [l.split("\t", 1) for l in lines]
            # Try to identify which part is label vs text
            if len(parts[0]) == 2:
                col0_lens = [len(p[0]) for p in parts[:20]]
                col1_lens = [len(p[1]) for p in parts[:20]]
                if sum(col0_lens) > sum(col1_lens):
                    df = pd.DataFrame({"text": [p[0] for p in parts], "label": [p[1] for p in parts]})
                else:
                    df = pd.DataFrame({"label": [p[0] for p in parts], "text": [p[1] for p in parts]})
                return df

        return pd.DataFrame({"text": lines})

    def preview(
        self,
        file_path: Union[str, Path],
        n_rows: int = 5,
        **kwargs
    ) -> pd.DataFrame:
        df = self.load(file_path, **kwargs)
        return df.head(n_rows)

    def export(
        self,
        df: pd.DataFrame,
        out_path: Union[str, Path],
        sanitize: bool = True,
        **kwargs
    ) -> Path:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if "text" in df.columns:
            if "label" in df.columns:
                with open(out, "w", encoding="utf-8") as f:
                    for _, row in df.iterrows():
                        f.write(f"{row['text']}\t{row['label']}\n")
            else:
                with open(out, "w", encoding="utf-8") as f:
                    for text_item in df["text"]:
                        f.write(f"{text_item}\n")
        else:
            df.to_csv(out, sep="\t", index=False)
        return out

    def to_embeddings(
        self,
        df: pd.DataFrame,
        text_column: str = "text",
        max_features: int = 100
    ) -> pd.DataFrame:
        """Helper to transform text column into TF-IDF numerical embedding features."""
        vec = TfidfVectorizer(max_features=max_features, stop_words="english")
        tfidf_mat = vec.fit_transform(df[text_column].fillna("").astype(str)).toarray()
        feature_names = [f"tfidf_{w}" for w in vec.get_feature_names_out()]
        feat_df = pd.DataFrame(tfidf_mat, columns=feature_names, index=df.index)
        other_cols = [c for c in df.columns if c != text_column]
        return pd.concat([df[other_cols], feat_df], axis=1)

