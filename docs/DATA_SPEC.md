# LabelLens Data Specification & Compatibility Contract

This document defines the supported tabular input schema, label hygiene policies, validation thresholds, weight defaults, and dataset provenance for LabelLens.

---

## 1. Input Format & Structure

LabelLens audits **tabular classification datasets** consisting of:
- Feature matrix $X \in \mathbb{R}^{N \times D}$ (numeric, categorical, date, or short text columns loaded via `src/labellens/data/adapters/`).
- Observed discrete label vector $\tilde{y} \in \{0, \dots, C-1\}^N$.
- Supported serialization formats: `.csv`, `.tsv`, `.parquet` (`.pq`), `.json`, `.jsonl` (`.ndjson`), `.sqlite` / `.db`, `.txt`.

---

## 2. Validation & Hygiene Rules (`src/labellens/validation/data_compatibility.py`)

| Rule | Policy / Threshold | Action Taken |
| :--- | :--- | :--- |
| **Missing / Empty / Variant Labels** | Any `NaN`, `None`, empty string, or placeholder (`""`, `"na"`, `"n/a"`, `"nan"`, `"none"`, `"null"`, `"unknown"`, `"?"`) | **Dropped explicitly before modeling**; exact count returned in `dropped_missing_labels` warning. Never coerced into a synthetic class. |
| **Minimum Dataset Size** | $N_{\text{valid}} < 20$ rows or $< 1$ feature | Rejected with compatibility error (`is_compatible = False`). |
| **Minimum Classes & Rows per Class** | $C < 2$ or smallest class $< 2$ samples | Rejected (stratified cross-validation requires $\ge 2$ examples per class). |
| **CV Folds Auto-Reduction** | Smallest class count $n_{\min} \in [2, 4]$ while target folds $= 5$ | Warns user and reduces stratified CV folds to $\min(5, n_{\min})$. |
| **High-Cardinality Categoricals** | Categorical columns with $> 30$ unique values | Flagged in validation report; `DataPreprocessor` supports optional capping/frequency grouping (`max_categorical_cardinality`). |
| **High Dimensionality Ratio** | $D / N_{\text{valid}} > 0.5$ | Emits warning noting distance-based $k$-NN (Signal B) and LOF (Signal D) sensitivity at high feature-to-row ratios. |
| **Label Detectability Check** | OOF linear accuracy lift over majority-class baseline | Measured via `DataCompatibilityValidator.check_label_detectability`. If accuracy does not exceed majority baseline, features may lack predictive signal for label-error detection. |

---

## 3. Signal Fusion Weight Reconciliation

- **`PriorityRankingEngine` actual default in code** ([`src/labellens/prioritization/priority_engine.py`](../src/labellens/prioritization/priority_engine.py)):  
  Equal weights `{signal_a: 0.25, signal_b: 0.25, signal_c: 0.25, signal_d: 0.25}` when `weights=None`.
- **`configs/default_config.yaml` specification**:  
  Configured as `{uncertainty: 0.30, neighborhood: 0.30, ensemble: 0.25, outlierness: 0.15}`.
- Both weight sets (plus dev-split tuned weights and Leave-One-Signal-Out ablations) are evaluated explicitly in the ablation benchmark ([`src/labellens/evaluation/protocol.py`](../src/labellens/evaluation/protocol.py)).

---

## 4. Benchmark Datasets & Citations

All experiments use offline public tabular datasets loaded via `sklearn.datasets` or bundled local files:

1. **Breast Cancer Wisconsin (Diagnostic)** (`breast_cancer`, 569 rows, 30 features, 2 classes)
   - *Source:* UCI Machine Learning Repository / `sklearn.datasets.load_breast_cancer`.
   - *Citation:* Street, W. N., Wolberg, W. H., & Mangasarian, O. L. (1993). Nuclear feature extraction for breast tumor diagnosis. *IS&T/SPIE International Symposium on Electronic Imaging*.
2. **Wine Recognition** (`wine`, 178 rows, 13 features, 3 classes)
   - *Source:* UCI Machine Learning Repository / `sklearn.datasets.load_wine`.
   - *Citation:* Forina, M., Parvus, M., Leardi, R., & Drava, G. (1988). PARVUS: An extendable package of programs for data exploration, classification and correlation.
3. **Adult Census Income** (`adult`, 32,561 full rows; stratified subsample used for rapid multi-seed protocol, 14 raw features, 2 classes)
   - *Source:* UCI Machine Learning Repository (`data/raw/adult/adult.data`).
   - *Citation:* Kohavi, R. (1996). Scaling up the accuracy of naive-Bayes classifiers: A decision-tree hybrid. *KDD*.
4. **Optical Recognition of Handwritten Digits** (`digits`, 1,797 rows, 64 features, 10 classes)
   - *Source:* UCI / `sklearn.datasets.load_digits`.
   - *Citation:* Alpaydin, E., & Kaynak, C. (1998). Cascading classifiers. *Kybernetika*.
5. **Iris Plants Database** (`iris`, 150 rows, 4 features, 3 classes)
   - *Source:* UCI / `sklearn.datasets.load_iris`.
   - *Citation:* Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems. *Annals of Eugenics*.
