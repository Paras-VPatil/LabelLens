# 🔍 LabelLens: Adaptive Label-Error Detection & Prioritization Engine

> **4-Week Pure Data Science Implementation & Empirical Validation Framework**  
> **Team:** Sarthak · Paras · Samruddhi  
> **Scope:** Pure Data Science (Algorithmic formulation, signal extraction, benefit-cost prioritization & empirical validation)

---

## 📌 1. Project Overview

Label errors in tabular datasets degrade model performance, mislead feature importance, and distort validation metrics. **LabelLens** is an end-to-end algorithmic framework that:
1. **Detects** label errors across 4 complementary signal dimensions.
2. **Prioritizes** candidates under human review budget constraints ($\text{Priority} = \frac{\text{Benefit}}{\text{Cost}}$).
3. **Applies** versioned corrections ($D_0 \to D_{\text{fixed}}$) with complete auditability.
4. **Validates** downstream metric recovery on controlled ground-truth corrupted benchmark suites ($5\%, 10\%, 20\%$ noise).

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
│       ├── signals/                 # [Week 2] Signal Extractors S_i in [0, 1]^N
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── signal_a_uncertainty.py    # [Paras] Entropy, Margin, Confidence
│       │   ├── signal_b_neighborhood.py   # [Sarthak] k-NN Neighbor Mismatch
│       │   ├── signal_c_ensemble.py       # [Paras] Model Disagreement & Variance
│       │   ├── signal_d_outlierness.py    # [Samruddhi] Isolation Forest & LOF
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
pytest tests/ -v
```

### Running Baseline Modeling & OOF Probability Engine (TASK-002)
```bash
python scripts/run_baseline.py
```

### Running Detection Signals A & C Extraction (TASK-003)
```bash
python scripts/run_signals.py
```

### Running Expected Correction Benefit Model (TASK 3.1)
```bash
python scripts/benchmark_benefit.py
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

## 🤝 5. Weekly Integration Contracts
Each week concludes with an interface synchronization session to verify numpy/pandas array shapes, column nomenclature, and serialization schemas before downstream consumption.
