# Benchmark Datasets for LabelLens (Multi-Format)

This directory contains representative datasets across multiple modalities and file formats formatted specifically for LabelLens label-error detection and priority ranking.

## 📁 Available Formats & Files

### 1. 📦 Apache Parquet (`.parquet`)
*Binary columnar format — 5x smaller, loads significantly faster with zero schema loss:*
- **`time_series_forda.parquet`**: 1,000 samples × 501 features (Automotive sensor readings, binary classification)
- **`graph_cora_papers.parquet`**: 2,708 samples × 1,435 features (Cora research paper word attributes, 7 classes)
- **`image_cifar10n_sample.parquet`**: 600 samples × 66 features (CIFAR-10 visual embeddings with real human label noise)

### 2. 🗄️ SQLite Database (`.sqlite` / `.db`)
*Single relational database file containing multiple dataset tables:*
- **`benchmarks.sqlite`**:
  - Table `forda_time_series` (Time-series benchmark)
  - Table `cifar10n_sample` (Image embedding benchmark)
  - Table `esc50_audio` (Audio classification benchmark)

### 3. 📄 JSON & JSON Lines (`.json`, `.jsonl`)
*Standard web and stream serialization formats:*
- **`audio_esc50_meta.json`**: JSON array of records (ESC-50 environmental audio dataset)
- **`audio_esc50_meta.jsonl`**: Newline-delimited JSON
- **`image_cifar10n_sample.jsonl`**: Newline-delimited JSON containing CIFAR-10N visual feature records

### 4. 📊 TSV & CSV (`.tsv`, `.csv`)
*Delimited tabular text formats:*
- **`graph_cora_papers.tsv`**: Tab-separated Cora dataset
- **`time_series_forda.csv`**: Comma-separated FordA dataset
- **`graph_cora_papers.csv`**: Comma-separated Cora dataset
- **`image_cifar10n_features_sample.csv`**: Comma-separated CIFAR-10N dataset
- **`audio_esc50_meta.csv`**: Comma-separated ESC-50 dataset

---

## 🚀 How to Use Any Format in LabelLens

### In the Web UI ([http://localhost:5173](http://localhost:5173)):
Drag & drop **any** `.parquet`, `.sqlite`, `.json`, `.jsonl`, `.tsv`, or `.csv` file directly into the upload area. The system will automatically detect the file format, parse columns, and profile the target classes.

### In Python:
```python
from labellens.ingestion.loader import DataLoader
from labellens.pipeline import LabelLensPipeline

loader = DataLoader()

# Load Parquet
df = loader.load("data/benchmark_datasets/time_series_forda.parquet")

# Or load SQLite
# df = loader.load("data/benchmark_datasets/benchmarks.sqlite")

# Or load JSONL
# df = loader.load("data/benchmark_datasets/image_cifar10n_sample.jsonl")

# Run analysis
pipeline = LabelLensPipeline()
results = pipeline.run(df, target_column="target")
print("Detected label issues:", len(results["ranked_queue"]))
```
