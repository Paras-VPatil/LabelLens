# 🔍 LabelLens: Adaptive Label-Error Detection & Prioritization Engine

> **Adaptive Label-Error Detection, Benefit-Cost Prioritization & Empirical Validation Platform**  
> **Team:** Sarthak · Paras · Samruddhi  
> **Scope:** Python ML Library (`src/labellens/`), FastAPI Backend (`backend/`), React UI (`frontend/`), and Leakage-Free Multi-Seed Evaluation (`scripts/reproduce_all.py`)

---

## 📌 1. Project Overview

Label errors in tabular datasets degrade model performance, mislead feature importance, and distort validation metrics. **LabelLens** is an end-to-end algorithmic framework and web application that:
1. **Validates** input schemas and drops missing/placeholder labels transparently ([`docs/DATA_SPEC.md`](docs/DATA_SPEC.md)).
2. **Detects** likely-wrong labels across **5 complementary signal dimensions (Signals A–E)**: Model Uncertainty (A), $k$-NN Neighborhood Disagreement (B), Ensemble Disagreement (C), Feature Outlierness (D), and Conflicting Duplicates (E).
3. **Prioritizes** candidates under human review budget constraints ($\text{Priority} = \frac{\text{Expected Benefit}}{\text{Review Cost} + \epsilon}$). It ranks rows for human review and **does not** impute missing labels.
4. **Applies** versioned corrections ($D_0 \to D_{\text{fixed}}$) with complete SQLite/JSON auditability.
5. **Validates** downstream metric recovery under a **leakage-free held-out clean test protocol** (`src/labellens/evaluation/protocol.py`) across multiple seeds, 95% Student-$t$ confidence intervals, and baselines including `cleanlab` (Confident Learning).

---

## 🏛️ 2. Architecture & Weekly Module Allocation

```
                                  END-TO-END DATA SCIENCE PIPELINE
                                  
[Public Clean Datasets] ──► [Samruddhi: Artificially Corrupt 5%/10%/20%] ──► Ground-Truth Benchmark Suites
           │
           ▼
[Input Tabular Data]    ──► [Sarthak: Module 1 Ingestion & Profiling]   ──► Clean Matrix (X, y)
                                                                                  │
                                                                                  ▼
                                                        [Paras: Module 2 Baseline Probabilities P(Y|X)]
                                                                                  │
┌─────────────────────────────────────────────────────────────────────────────────┴───────────────────┐
│ WEEK 2: DETECTION SIGNALS                                                                           │
│ • Paras: Signal A (Entropy / Margin / Confidence) + Signal C (Ensemble Disagreement)                │
│ • Sarthak: Signal B (k-NN Feature-Space Neighborhood Disagreement)                                 │
│ • Samruddhi: Signal D (Isolation Forest / LOF Outlierness)                                          │
└─────────────────────────────────────────────────┬───────────────────────────────────────────────────┘
                                                  ▼
                  [Samruddhi: Signal P/R Validation vs Known Noise Injections (ROC-AUC / PR-AUC)]
                                                  │
┌─────────────────────────────────────────────────┴───────────────────────────────────────────────────┐
│ WEEK 3: SCORING & PRIORITIZATION                                                                    │
│ • Samruddhi: Expected Correction Benefit [P(wrong) × Validation Delta Impact]                       │
│ • Sarthak: Review Cost / Difficulty [Class-Distance Metric Heuristic]                               │
│ • Paras: Normalized Score Fusion & Priority Ranking [Benefit ÷ Cost] ──► Top-K Review Queue        │
└─────────────────────────────────────────────────┬───────────────────────────────────────────────────┘
                                                  ▼
┌─────────────────────────────────────────────────────────────────────────────────────────────────────┐
│ WEEK 4: CORRECTION LOOP & EMPIRICAL PROOF                                                           │
│ • Sarthak: Dataset Correction Application & Versioning Engine (D_0 -> D_fixed) + Audit Logs         │
│ • Paras: Downstream Retraining & Multi-Metric Model Evaluation (Accuracy, F1-Macro, Balanced Acc)   │
│ • Samruddhi: Empirical Benchmark Proof — Priority Ranking vs Random Review at 5%, 10%, 20% Budgets  │
└─────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 🗂️ 3. Repository File Structure

```
LabelLens/
├── .gitignore
├── README.md
├── pyproject.toml
├── requirements.txt
│
├── configs/
│   ├── default_config.yaml          # Global pipeline hyperparameters
│   ├── signals_config.yaml          # Signal extraction parameter configs
│   └── benchmark_config.yaml        # Noise injection & simulation budgets
│
├── data/
│   ├── raw/                         # Raw input datasets (.csv, .parquet)
│   ├── processed/                   # Standardized numerical matrices (X, y)
│   ├── benchmarks/                  # Synthetic corrupted testbeds (5%, 10%, 20%)
│   └── versions/                    # Frozen dataset snapshots (D_0, D_fixed)
│
├── artifacts/
│   ├── models/                      # Serialized model estimators
│   ├── reports/                     # Signal benchmark tables & metric reports
│   └── logs/                        # Structured human-review audit logs
│
├── notebooks/                       # Exploratory & validation notebooks
│
├── src/
│   └── labellens/
│       ├── __init__.py
│       ├── pipeline.py              # Unified end-to-end driver
│       │
│       ├── config/                  # Pydantic schemas & YAML loader
│       │   ├── __init__.py
│       │   ├── schema.py
│       │   └── loader.py
│       │
│       ├── ingestion/               # [Week 1 - Sarthak] Loader, Profiling & Preprocessing
│       │   ├── __init__.py
│       │   ├── loader.py
│       │   ├── profiler.py
│       │   └── preprocessor.py
│       │
│       ├── synthetic/               # [Week 1 - Samruddhi] Noise Generator & Benchmark Suites
│       │   ├── __init__.py
│       │   ├── noise_generator.py
│       │   └── benchmark_suites.py
│       │
│       ├── baseline/                # [Week 1 - Paras] Model Zoo & Out-of-Fold Estimation
│       │   ├── __init__.py
│       │   ├── models.py
│       │   └── oof_estimator.py
│       │
│       ├── signals/                 # Detection Signal Extractors S_i in [0, 1]^N
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── signal_a_uncertainty.py    # Entropy, Margin, Confidence
│       │   ├── signal_b_neighborhood.py   # k-NN Neighbor Mismatch
│       │   ├── signal_c_ensemble.py       # Model Disagreement & Variance
│       │   ├── signal_d_outlierness.py    # Isolation Forest & LOF
│       │   ├── signal_e_conflict.py       # Exact/Near-Duplicate Conflicting Labels
│       │   └── signal_extractor.py        # Coordinator
│       │
│       ├── validation/              # [Week 2 - Samruddhi] Signal Benchmark Engine
│       │   ├── __init__.py
│       │   ├── metrics.py           # Precision@K, Recall@K, ROC-AUC, PR-AUC
│       │   └── signal_validator.py
│       │
│       ├── prioritization/          # [Week 3] Benefit-Cost Modeling & Top-K Ranking
│       │   ├── __init__.py
│       │   ├── benefit_model.py     # [Samruddhi] Expected Benefit P(wrong) * delta_val
│       │   ├── cost_estimator.py    # [Sarthak] Distance-based Review Cost Heuristic
│       │   └── priority_engine.py   # [Paras] Weighted Fusion & Priority = Benefit / Cost
│       │
│       ├── correction/              # [Week 4 - Sarthak] Versioning & Audit Logs
│       │   ├── __init__.py
│       │   ├── versioning.py        # DatasetVersionManager (D_0 -> D_fixed)
│       │   └── audit_logger.py      # Immutable decision trail logger
│       │
│       ├── evaluation/              # [Week 4 - Paras & Samruddhi] Retraining & Empirical Proof
│       │   ├── __init__.py
│       │   ├── retrainer.py         # [Paras] Retraining & before/after metric deltas
│       │   ├── benchmark_proof.py   # [Samruddhi] Priority vs Random review simulation
│       │   └── curves.py            # F1 & Accuracy recovery curve visualizer
│       │
│       └── utils/                   # Shared logging & plotting utilities
│           ├── __init__.py
│           ├── logger.py
│           └── visualization.py
│
└── tests/                           # Unit & integration test suite
    ├── __init__.py
    ├── conftest.py
    ├── test_ingestion.py
    ├── test_synthetic_noise.py
    ├── test_signals.py
    ├── test_prioritization.py
    └── test_correction_and_retraining.py
```

---

## 🚀 4. Quickstart

### Installation
```bash
# Clone the repository and install in editable mode with dependencies
pip install -e .
```

### Running Tests
```bash
pytest -q
```

### One-Command Benchmark Reproduction
Regenerates all multi-seed tables, ablations, calibration checks, and figures into `artifacts/results/` and `artifacts/figures/`:
```bash
python -u scripts/reproduce_all.py          # Full multi-seed suite (20 seeds for BC/Wine/Iris, 10 for Adult/Digits)
python -u scripts/reproduce_all.py --quick  # Fast smoke reproduction (2 seeds)
```

### Running the End-to-End Pipeline
```python
import pandas as pd
from labellens.pipeline import LabelLensPipeline

# 1. Initialize Pipeline
pipeline = LabelLensPipeline()

# 2. Ingest Tabular Data
df = pd.read_csv("data/raw/dataset.csv")

# 3. Execute Detection & Prioritization
results = pipeline.run(df, target_column="target")

# 4. Inspect Prioritized Review Queue
print(results["ranked_queue"].head(10))
```

---

## 📊 5. Leakage-Free Multi-Seed Evaluation (10% Noise, 10% Review Budget)

> **Note:** Earlier single-seed (`seed=42`) tables from initial development evaluated cross-validation without a clean test holdout and have been retired. All numbers below come from [`src/labellens/evaluation/protocol.py`](src/labellens/evaluation/protocol.py): stratified **70/30 clean test holdout**, noise injected **only into training data**, **20 seeds** (10 seeds for `Adult (1500 sub)` and `Digits`), 20-draw random baseline averaging, and **95% Student-$t$ confidence intervals** (`artifacts/results/protocol_summary_10pct.csv`).

### Recall@10% & Held-Out Test F1-Macro (`instance_dependent` 10% Noise, 10% Budget)

| Dataset | Seeds | Random Recall@10% | **LabelLens Recall@10%** | Cleanlab Recall@10% | Neighbor-Only Recall@10% | **LabelLens F1-Macro** | Cleanlab F1-Macro | Oracle F1-Macro |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Breast Cancer** | 20 | 0.1001 ± 0.0055 | **0.7800 ± 0.0239** | 0.8162 ± 0.0191 | 0.8075 ± 0.0178 | **0.9654 ± 0.0066** | 0.9700 ± 0.0060 | 0.9724 ± 0.0060 |
| **Wine** | 20 | 0.1029 ± 0.0113 | **0.6667 ± 0.0537** | 0.8542 ± 0.0332 | 0.8458 ± 0.0317 | **0.9732 ± 0.0075** | 0.9855 ± 0.0076 | 0.9861 ± 0.0068 |
| **Iris** | 20 | 0.0960 ± 0.0122 | **0.5950 ± 0.0687** | 0.7250 ± 0.0426 | 0.7250 ± 0.0452 | **0.9474 ± 0.0191** | 0.9542 ± 0.0178 | 0.9599 ± 0.0165 |
| **Adult (1500 sub)** | 10 | 0.1037 ± 0.0039 | **0.2771 ± 0.0258** | 0.2943 ± 0.0300 | 0.2886 ± 0.0238 | **0.7541 ± 0.0148** | 0.7625 ± 0.0149 | 0.7571 ± 0.0143 |
| **Digits** | 10 | 0.1002 ± 0.0040 | **0.7079 ± 0.0274** | 0.8579 ± 0.0143 | 0.8754 ± 0.0197 | **0.9488 ± 0.0055** | 0.9596 ± 0.0035 | 0.9697 ± 0.0041 |

> **Honest Takeaways:**
> - Under equal `0.25` fusion weights, LabelLens substantially outperforms random review across every dataset, but trails `cleanlab` and `neighborhood_only` (Signal B) on Recall@10% because `outlier_only` (Signal D) and `ensemble_only` (Signal C) dilute the score on clean in-distribution flips.
> - **Ablation (`artifacts/results/ablation_and_weights.csv`, 20 seeds, `instance_dependent` 10% noise, 10% budget):** Dropping Signal B drops Recall@10% from `0.7800` -> `0.6425 ± 0.0294` on Breast Cancer and `0.6667` -> `0.4250 ± 0.0692` on Wine; dropping Signal D raises Recall@10% to `0.7937 ± 0.0237` (Breast Cancer) and `0.7417 ± 0.0505` (Wine). Using `configs/default_config.yaml` weights (`0.30/0.30/0.25/0.15`) improves Recall@10% to `0.7962 ± 0.0241` (Breast Cancer) and `0.7125 ± 0.0586` (Wine), and dev-split tuned weights reach `0.8037 ± 0.0225` on Breast Cancer.

---

## 🛠️ 6. Supported Modalities & Verification

- **Tabular Datasets (`.csv`, `.tsv`, `.parquet`, `.json`, `.jsonl`, `.sqlite`/`.db`, `.txt`):** Full production support with schema & missing-label validation (`src/labellens/validation/data_compatibility.py`, [`docs/DATA_SPEC.md`](docs/DATA_SPEC.md)), 5 detection signals (`A` Uncertainty, `B` Neighborhood, `C` Ensemble, `D` Outlierness, `E` Conflicting Duplicates), FastAPI backend, and React UI.
- **Image Archives (`.zip` class folders / `labels.csv`, experimental):** `ImageFolderAdapter` (`src/labellens/data/adapters/image_adapter.py`) with offline Pillow+NumPy visual features (optional `labellens[images]` `torch`/`torchvision` extra), visual thumbnail previews in the Review Queue, end-to-end tests (`tests/test_image_support.py`), and a 5-seed offline synthetic benchmark (`artifacts/results/image_benchmark_summary.csv`).
- **Automated Test Suite:** `173/173` tests passing (`pytest -q`, spanning core ML pipeline, signals A–E, data compatibility, audit kit, image `.zip` support, and FastAPI backend endpoints) + `npm --prefix frontend run build` passing (`USE_MOCK=false`, mock layer stripped from production bundle).


