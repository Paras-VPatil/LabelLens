"""
Image Dataset Adapter & Visual Feature Extractor for LabelLens.
Supports .zip archives of class-labeled image folders (or labels.csv/metadata.csv)
and local image directories, using optional torchvision pretrained CNN embeddings
with a zero-network Pillow + NumPy visual feature fallback.
"""

import io
import os
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from PIL import Image

from labellens.data.adapters.base import BaseDataAdapter

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".gif", ".tif", ".tiff"}


def _extract_handcrafted_features(img: Image.Image) -> np.ndarray:
    """
    Deterministic, offline visual feature vector (72 floats) from an image:
      - Per-channel RGB mean, std, 25th/50th/75th percentiles (15)
      - 8-bin normalized RGB color histograms (24)
      - 4x4 spatial luminance block means (16)
      - 4x4 spatial edge-gradient energy means (16)
      - Aspect ratio log(w/h) (1)
    """
    orig_w, orig_h = max(1, img.width), max(1, img.height)
    aspect = float(np.log(orig_w / orig_h))

    rgb = img.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0  # (64, 64, 3)

    feats: List[float] = []
    # 1. Channel summary statistics (15)
    for c in range(3):
        ch = arr[:, :, c]
        q25, q50, q75 = np.percentile(ch, [25.0, 50.0, 75.0])
        feats.extend([float(ch.mean()), float(ch.std()), float(q25), float(q50), float(q75)])

    # 2. 8-bin RGB histograms (24)
    for c in range(3):
        hist, _ = np.histogram(arr[:, :, c], bins=8, range=(0.0, 1.0))
        hist = hist.astype(np.float32) / max(1.0, float(hist.sum()))
        feats.extend(hist.tolist())

    # 3. 4x4 spatial luminance + edge energy grid (16 + 16)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad = np.sqrt(gx * gx + gy * gy)

    gray_blocks = gray.reshape(4, 16, 4, 16).mean(axis=(1, 3)).ravel()
    grad_blocks = grad.reshape(4, 16, 4, 16).mean(axis=(1, 3)).ravel()
    feats.extend(gray_blocks.tolist())
    feats.extend(grad_blocks.tolist())

    # 4. Aspect ratio (1)
    feats.append(aspect)
    return np.asarray(feats, dtype=np.float32)


class ImageFeatureExtractor:
    """Extracts fixed-length numeric embeddings from images (torchvision optional, Pillow offline fallback)."""

    def __init__(self, backend: str = "auto", use_pretrained: bool = False):
        """
        Args:
            backend: 'auto', 'handcrafted', or 'torchvision'.
            use_pretrained: When True and torch+torchvision are installed, attempt ResNet18 embeddings.
                            Defaults to False for deterministic, zero-network offline execution.
        """
        self.backend = backend
        self.use_pretrained = use_pretrained
        self._torch_model = None
        self._torch_transform = None
        self._active_backend = self._resolve_backend()

    def _resolve_backend(self) -> str:
        if self.backend == "handcrafted":
            return "handcrafted"
        if self.backend == "torchvision" or (self.backend == "auto" and self.use_pretrained):
            try:
                import torch
                import torchvision.models as models
                import torchvision.transforms as T

                weights = models.ResNet18_Weights.DEFAULT if self.use_pretrained else None
                model = models.resnet18(weights=weights)
                model.fc = torch.nn.Identity()
                model.eval()
                self._torch_model = model
                self._torch_transform = T.Compose([
                    T.Resize((224, 224)),
                    T.ToTensor(),
                    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])
                return "torchvision"
            except Exception:
                return "handcrafted"
        return "handcrafted"

    def extract_batch(self, images: List[Image.Image]) -> np.ndarray:
        """Extract (N, D) float32 feature matrix from a list of PIL Images."""
        if not images:
            return np.empty((0, 72), dtype=np.float32)

        if self._active_backend == "torchvision" and self._torch_model is not None:
            import torch

            tensors = [self._torch_transform(im.convert("RGB")) for im in images]
            batch = torch.stack(tensors, dim=0)
            with torch.no_grad():
                emb = self._torch_model(batch).cpu().numpy().astype(np.float32)
            return emb

        return np.vstack([_extract_handcrafted_features(im) for im in images])


class ImageFolderAdapter(BaseDataAdapter):
    """
    Adapter for image classification archives (.zip) and directories.

    Supported layouts inside .zip:
      1. Folder-per-class: <optional_root>/<class_name>/<image_file>
      2. Metadata CSV: labels.csv or metadata.csv with image path + label columns
    """

    def __init__(self, use_pretrained: bool = False, max_images: int = 10000):
        self.extractor = ImageFeatureExtractor(backend="auto", use_pretrained=use_pretrained)
        self.max_images = max_images

    @property
    def name(self) -> str:
        return "image_folder"

    @property
    def supported_extensions(self) -> List[str]:
        return [".zip"]

    def detect(self, file_path: Union[str, Path], file_bytes: Optional[bytes] = None) -> bool:
        path = Path(file_path)
        if path.is_dir():
            return True
        if path.suffix.lower() == ".zip":
            return True
        if file_bytes and file_bytes[:4] == b"PK\x03\x04":
            return True
        return False

    @staticmethod
    def _is_safe_zip_member(member_name: str) -> bool:
        norm = member_name.replace("\\", "/")
        if norm.startswith("/") or ".." in norm.split("/"):
            return False
        if norm.startswith("__MACOSX/"):
            return False
        return True

    @staticmethod
    def _infer_labels_from_paths(relpaths: List[str]) -> List[str]:
        """Infer class labels from parent folder names, stripping common single top-level root."""
        parts_list = [p.replace("\\", "/").strip("/").split("/") for p in relpaths]
        # Strip shared top-level wrapper folder (e.g. 'dataset/cats/1.jpg' -> ['cats', '1.jpg'])
        if parts_list and all(len(parts) >= 3 for parts in parts_list):
            roots = {parts[0] for parts in parts_list}
            if len(roots) == 1:
                parts_list = [parts[1:] for parts in parts_list]

        labels = []
        for parts in parts_list:
            if len(parts) >= 2:
                labels.append(parts[-2])
            else:
                labels.append("unlabeled")
        return labels

    def load(
        self,
        file_path: Union[str, Path],
        na_values: Optional[Union[str, list]] = None,
        **kwargs,
    ) -> pd.DataFrame:
        path = Path(file_path)
        if path.is_dir():
            return self.load_directory(path)
        if not path.exists():
            raise FileNotFoundError(f"Image archive not found: {path}")

        max_imgs = int(kwargs.get("max_images", self.max_images))
        images: List[Image.Image] = []
        relpaths: List[str] = []
        csv_labels_map: Optional[Dict[str, str]] = None

        with zipfile.ZipFile(path, "r") as zf:
            names = [n for n in zf.namelist() if not n.endswith("/") and self._is_safe_zip_member(n)]

            # Check for optional metadata CSV inside archive
            meta_candidates = [n for n in names if Path(n).name.lower() in {"labels.csv", "metadata.csv"}]
            if meta_candidates:
                try:
                    with zf.open(meta_candidates[0]) as mf:
                        meta_df = pd.read_csv(mf)
                    img_col = next(
                        (c for c in meta_df.columns if c.lower() in {"image", "image_path", "file", "filename", "path"}),
                        meta_df.columns[0],
                    )
                    lbl_col = next(
                        (c for c in meta_df.columns if c.lower() in {"label", "target", "class", "category"}),
                        meta_df.columns[-1],
                    )
                    csv_labels_map = {
                        str(row[img_col]).replace("\\", "/").lstrip("./"): str(row[lbl_col])
                        for _, row in meta_df.iterrows()
                    }
                except Exception:
                    csv_labels_map = None

            img_members = sorted(
                [n for n in names if Path(n).suffix.lower() in IMAGE_EXTENSIONS]
            )[:max_imgs]

            if not img_members:
                raise ValueError(f"No supported image files ({', '.join(sorted(IMAGE_EXTENSIONS))}) found in '{path.name}'.")

            for m_name in img_members:
                try:
                    with zf.open(m_name) as f:
                        im = Image.open(io.BytesIO(f.read()))
                        im.load()
                        images.append(im)
                        relpaths.append(m_name)
                except Exception:
                    continue

        if not images:
            raise ValueError(f"Failed to decode any valid images from '{path.name}'.")

        if csv_labels_map:
            labels = [
                csv_labels_map.get(rp.replace("\\", "/"), csv_labels_map.get(Path(rp).name, "unlabeled"))
                for rp in relpaths
            ]
        else:
            labels = self._infer_labels_from_paths(relpaths)

        X_feats = self.extractor.extract_batch(images)
        cols = [f"img_f{i}" for i in range(X_feats.shape[1])]
        df = pd.DataFrame(X_feats, columns=cols)
        df["target"] = labels
        df.attrs["image_relpaths"] = relpaths
        df.attrs["modality"] = "image"
        df.attrs["feature_backend"] = self.extractor._active_backend
        return df

    def load_directory(self, dir_path: Union[str, Path]) -> pd.DataFrame:
        """Load class-structured image directory into feature DataFrame."""
        root = Path(dir_path)
        if not root.exists() or not root.is_dir():
            raise FileNotFoundError(f"Image directory not found: {root}")

        img_files = sorted(
            [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        )[: self.max_images]
        if not img_files:
            raise ValueError(f"No images found in directory '{root}'.")

        images: List[Image.Image] = []
        relpaths: List[str] = []
        labels: List[str] = []
        for p in img_files:
            try:
                im = Image.open(p)
                im.load()
                images.append(im)
                rel = str(p.relative_to(root)).replace("\\", "/")
                relpaths.append(rel)
                labels.append(p.parent.name if p.parent != root else "unlabeled")
            except Exception:
                continue

        X_feats = self.extractor.extract_batch(images)
        cols = [f"img_f{i}" for i in range(X_feats.shape[1])]
        df = pd.DataFrame(X_feats, columns=cols)
        df["target"] = labels
        df.attrs["image_relpaths"] = relpaths
        df.attrs["modality"] = "image"
        df.attrs["feature_backend"] = self.extractor._active_backend
        return df

    def export(
        self,
        df: pd.DataFrame,
        out_path: Union[str, Path],
        sanitize: bool = True,
        **kwargs,
    ) -> Path:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        return out
