# LabelLens: Launch Gaps & Task-wise Roadmap

> **Status Note (Updated Dec 2026):** This document is an archived historical code review from 3 Nov 2026. Since then, all "fake numbers" in `/benchmark` and `/results` have been replaced with real cross-validated retraining and OOF/Confident-Learning metrics (`backend/tests/test_no_fabricated_metrics.py`), state moved from `state.json` to SQLite (WAL) + `.npz` arrays, target confirmation UI and Signal E (Conflicting Duplicates) were added, and the evaluation was upgraded to a leakage-free 20-seed protocol (`src/labellens/evaluation/protocol.py`, `scripts/reproduce_all.py`). Remaining product items such as multi-user authentication/login and real-world human audit scoring remain open for public SaaS deployment.

*Based on a code review of LabelLens-main (backend, frontend, core library, tests, configs). Prepared 3 Nov 2026.*

## 1. Where the project stands today

**What is genuinely strong**

- A real, working ML engine: 4 detection signals (uncertainty, k-NN neighborhood, ensemble disagreement, outlierness), benefit/cost prioritization, correction + versioning modules, and a benchmark-proof framework.
- Clean modular code (`ingestion → baseline/OOF → signals → prioritization → correction → evaluation`).
- A FastAPI backend and a React frontend with 8 pages (Upload, Dashboard, Job Progress, Results, Review Queue, Record Detail, Corrections, Benchmark).
- Tests: I ran them. 119/119 core tests and 15/15 backend tests pass (the two `tests/` folders clash if run in one pytest command, which is a small fix).
- Good early evidence on synthetic noise: e.g. Breast Cancer 20% noise, F1 0.748 → 0.934 with priority review.

**What it is today, honestly**

- A strong **research prototype for tabular classification**, not yet a product.
- Accepts only `.csv`, `.data`, `.parquet`. Classification labels only. One user, no login. Jobs run in a Python thread. State is saved in one `state.json` file. Proof is on 2 small datasets (569 and 178 rows) with *synthetic* noise.

## 2. Fix first: places where the product shows numbers that are not real

These are the most important items. A label-quality tool lives or dies on trust, and a customer who finds a fake number will not come back.

| # | Where | Problem | Fix |
| --- | --- | --- | --- |
| 1 | `GET /jobs/{id}/benchmark` | Before/after F1, accuracy, AUC and the budget curves are formulas like `base_f1 + 0.048`. `corrections_applied` falls back to `5`. | Compute from a real retrain on the corrected data (the `DownstreamRetrainer` already exists). Show "not available yet" until corrections exist. |
| 2 | Results payload | `estimated_correction_impact` is hard-coded `0.045`. | Use the real benefit model output. |
| 3 | Results payload | `confidence_buckets` are fixed percentages (5/10/20/30/35%) of total rows. | Histogram the real OOF confidences. |
| 4 | Corrections API | `priority_score` is hard-coded `0.85` for every correction. | Store the real score of the record. |
| 5 | Priority level | "High" simply means given label ≠ predicted label. "Medium/Low" use arbitrary 0.4/0.5 cut-offs. | Define tiers from calibrated error probability and review budget. |
| 6 | Health score | `1 − suspicious/total` is a heuristic, not an estimate of label noise. | Use a noise-rate estimator (e.g. confident-learning style) and show a confidence interval. |
| 7 | Corrections flow | Backend stores corrections as log entries; from the files I read it does not call the `correction/versioning` and `audit_logger` modules you built. | Wire the existing version manager and audit logger into the API. |
| 8 | Target column | Falls back to "last column" silently. Task type is guessed. | Make the user confirm target and task type in the UI. |

Also: README claims are based on synthetic noise only. Before launch, test on at least a few datasets with **real, human-verified label errors** and report that honestly.

## 3. Complete list of what is missing for launch

### 3.1 Data-science and algorithm gaps

- Only classification is supported. No **regression**, **multi-label**, **ordinal**, or **sequence/token** labels.
- Preprocessing is one-hot + scaling only. High-cardinality categoricals, text columns, dates, IDs, and mixed types are not handled well (one-hot can explode memory).
- No **calibration** of probabilities, so "P(wrong)" is not a true probability.
- No **class-imbalance** handling in OOF models or signals.
- Signal weights (0.30/0.30/0.25/0.15) are fixed by hand. No learned or tuned fusion, no per-dataset adaptation.
- Only 3 baseline models, and neither tuned nor swappable by the user. LightGBM is in requirements but not used in the pipeline.
- No **duplicate / near-duplicate / conflicting-label** detection (same features, different labels), which is one of the most common real errors.
- No **feature-level** issues: leakage, constant columns, drifting columns.
- No **explanations** for why a row was flagged (which signal, which neighbors, which features).
- No **active-learning loop**: reviewer decisions are not used to improve the next ranking.
- No **annotator-aware** methods (multiple labelers, agreement, per-annotator quality).
- Scalability not proven. Adult (32k rows) is the biggest test; RF + XGBoost + k-NN + LOF on millions of rows will not work as written. The test suite alone takes about 3 minutes.
- Reproducibility: seeds exist, but no saved model/config snapshot per job.

### 3.2 Data-type coverage gaps (see section 4 for the full plan)

- No Excel, JSON/JSONL, TSV, SQL, Feather, Avro, SAS/SPSS/Stata, HDF5, ARFF, LibSVM.
- No text, image, audio, video, time-series, graph, document, or multimodal support.
- No connectors: cloud storage, databases, Hugging Face, Kaggle, URL, labeling tools.
- Upload is whole-file in memory with a 100 MB cap. No chunked or resumable upload.

### 3.3 Backend and infrastructure gaps

- **Job execution:** `threading.Thread` inside the API process. A restart kills running jobs. Need a real queue and workers (Celery/RQ/Arq + Redis, or a managed queue) with retries, timeouts, resource limits, and cancel that actually stops work (today cancel only flips a status flag).
- **Database:** everything is in memory plus one JSON file (`state.json`) rewritten on every change, with errors swallowed (`except: pass`). Results, including full OOF matrices and signals, are stored as JSON. Need PostgreSQL + migrations, and object storage (S3/GCS/MinIO) for files and large arrays (Parquet/NumPy).
- **Pagination and performance:** review queue endpoints load the whole result into memory.
- **No authentication, users, orgs, projects, roles, or API keys.** CORS is `*`. Any visitor can see every dataset and job.
- **No rate limits, quotas, or upload validation** (file-type sniffing, zip bombs, malicious files, formula injection in CSV export).
- **Data privacy:** uploaded data sits in plain files in `data/uploads`. No encryption, retention policy, deletion guarantee, or audit of who viewed what.
- **Observability:** no structured logging, metrics, tracing, error tracking (Sentry), or alerts.
- **Deployment:** no Dockerfile, docker-compose, CI/CD, environments (dev/staging/prod), IaC, health/readiness probes, or backups. Only `start_all.bat/.ps1` for local Windows use.
- **API quality:** no versioning (`/v1`), some endpoints accept raw `dict` bodies without schemas, duplicate route mounting (`/jobs` and `/api/jobs`), `datetime.utcnow()` deprecated.

### 3.4 Frontend and UX gaps

- Login, signup, workspace/project switcher, settings, billing pages.
- Dataset preview (first rows, column types), column mapping, target/task confirmation, and data-quality warnings before the run.
- **Media-aware review UI:** image viewer, text diff/highlight, audio player with waveform, time-series chart, document viewer. Today the record page shows a row table only.
- Reviewer workflow: assignment, multiple reviewers, consensus/conflict, comments, keyboard shortcuts, undo, progress, reviewer productivity stats.
- Undo/redo and **version history** UI (compare D\_0 vs D\_fixed).
- Export options: corrected dataset in the *original* format, a diff/patch file, an audit report (PDF), and a shareable report.
- Real-time job updates (polling now; add WebSocket/SSE), notifications (email/Slack).
- Accessibility (WCAG), mobile layout, empty/error states, onboarding tour, in-app help.
- Mock data layer (`USE_MOCK`) should be removed from production builds.
- Frontend tests exist (4 files) but cover little; no end-to-end tests (Playwright/Cypress).

### 3.5 Quality, testing, and security gaps

- No CI pipeline, no coverage target, no load/performance tests, no failure-injection tests.
- No tests on dirty real-world data: broken encodings, mixed delimiters, giant files, empty target, one-class target, all-missing columns, duplicate column names.
- No threat model, dependency scanning, secret management, or penetration test.
- Repo hygiene: large binaries are committed (`adult.zip`, `X.npy` \~27 MB, 16 duplicate files in `data/uploads`). Move to Git LFS or remove, and clean `.gitignore`.

### 3.6 Product, business, and legal gaps

- Clear target customer and use case (ML teams? data-labeling vendors? researchers?) and a one-line value proposition.
- Pricing and plans, usage metering, billing (Stripe), free tier limits.
- Terms of Service, Privacy Policy, Data Processing Agreement; GDPR/DPDP (India) handling for personal data; licenses of dependencies and of the bundled datasets.
- Support channel, status page, SLA, incident process.
- Website/landing page, docs site, API reference, tutorials, sample datasets, demo video.
- Name/trademark check for "LabelLens" (the name is used by other products).
- Competitive positioning (e.g. cleanlab, Argilla, Label Studio plugins, Encord, Lightly): decide what you do better.
- SDK (`pip install labellens`) and CLI so users can run it in notebooks and pipelines, and packaging/versioning for the core library.

## 4. Supporting all kinds of data, not only CSV and tables

### 4.1 The key design idea

Your signals need only three things: a **feature matrix X** (any numeric vector per sample), the **given labels y**, and **out-of-fold probabilities P(y|X)**. So you do not rewrite the engine for every data type. You add an **adapter layer** that turns any data type into `(sample_id, X_embedding, y, preview)`, then reuse Signals A, B, C, D, benefit/cost ranking, correction, and versioning.

```
Any source → Connector → Adapter (per modality) → Embedding/Features → [existing engine] → Ranked review queue → Modality-specific review UI → Export in original format
```

**Honest limits**

- "Every kind of data" cannot ship on day one. Quality depends on the embedding model for each modality, and some label types (bounding boxes, segmentation masks, token-level tags) need their own specialised detection methods, not just embeddings.
- Plan it in tiers: build a few well, with benchmarks for each, then add more.

### 4.2 Supported data by tier

**Tier 1: all tabular formats (ship in v1)** CSV, TSV, custom delimiters, Excel (.xlsx/.xls), Parquet, Feather/Arrow, JSON, JSONL/NDJSON, ORC, Avro, SQLite, SQL databases (Postgres/MySQL/BigQuery/Snowflake), HDF5, SAS/SPSS/Stata, ARFF, LibSVM, compressed versions (.gz/.zip/.bz2).

**Tier 2: text, images, documents (ship in v1 or v1.1)**

- *Text:* CSV/JSONL with a text column, folders of .txt, Hugging Face datasets. Embeddings: sentence-transformers (with TF-IDF fallback for offline/low-cost). Label types: single-label, multi-label, sentiment, topic, intent, toxicity.
- *Images:* folder-per-class, CSV of paths + labels, ImageNet-style, zip upload. Embeddings: CLIP / DINOv2 / ViT. Label type: classification first.
- *Documents:* PDF, DOCX, HTML, email → extract text (OCR for scans, e.g. Tesseract) → text pipeline.

**Tier 3: audio, time series, sensor (v1.2)**

- *Audio:* WAV/MP3/FLAC folders or CSV of paths. Embeddings: wav2vec2 / Whisper encoder / CLAP. Tasks: speaker, emotion, sound-event, command classification.
- *Time series / sensor / signals:* CSV/Parquet/HDF5 with windowing. Features: catch22/tsfresh or a small 1D-CNN/transformer embedding. Tasks: activity recognition, ECG/EEG, predictive maintenance.

**Tier 4: structured, rich, and specialised (v2)**

- *Video:* sample frames/clips, then image or video-model embeddings.
- *Graph:* node classification (edge lists, GraphML), node2vec/GNN embeddings.
- *Object detection and segmentation:* COCO, YOLO, Pascal VOC. Needs special signals (missing boxes, wrong class, loose boxes, wrong mask).
- *Token-level NLP:* NER and sequence tagging (CoNLL), per-token disagreement.
- *Medical imaging:* DICOM, NIfTI (privacy and regulatory heavy).
- *Geospatial/remote sensing:* GeoTIFF, shapefiles.
- *3D / point clouds, multimodal (image+text), LLM data (instruction/preference/RLHF pairs).*

**Label types to support across modalities:** binary, multiclass, multi-label, ordinal, regression (continuous label noise), hierarchical classes, sequence/token, bounding box, mask, pairwise preference.

### 4.3 Imports, scale, and integrations

- **Connectors:** local upload, URL, S3/GCS/Azure Blob, Hugging Face Hub, Kaggle, Google Drive, databases.
- **Label-tool imports/exports:** Label Studio, CVAT, Labelbox, Roboflow, Doccano, Prodigy, so users can push corrections back to where they labelled.
- **Scale:** replace in-memory pandas with Polars/DuckDB/Arrow for tabular; chunked embedding extraction with GPU workers; approximate nearest neighbors (FAISS/hnswlib) instead of exact k-NN; sampling for large sets with full-data scoring later; store embeddings once and reuse.
- **Plug-in architecture:** a `DataAdapter` interface (`detect()`, `load()`, `to_features()`, `preview()`, `export()`) so new data types can be added without touching the engine.

## 5. Task-wise roadmap

Estimates assume a team of 3 working full time. They are rough; treat them as planning ranges, not promises. Total to a credible public beta (tabular + text + images): **about 20–24 weeks**.

### Phase 0: Truth and stabilisation (Weeks 1–2)

- **T0.1** Replace the hard-coded benchmark, impact, confidence-bucket, and priority-score values with real computed values (section 2, items 1–4). *Done when:* no constant metric appears anywhere in API responses; test asserts values change with data.
- **T0.2** Define priority tiers and health score properly; add noise-rate estimate. *Done when:* documented formula and unit tests.
- **T0.3** Wire `DatasetVersionManager`, `label_corrector`, and `audit_logger` into the API; corrections create `D_fixed_vN` with a full audit trail.
- **T0.4** Target/task-type confirmation step in the upload flow.
- **T0.5** Fix test layout (one pytest run for everything), add GitHub Actions CI, remove committed large binaries, add Git LFS where needed.
- **T0.6** Run on 3–5 datasets with real known label errors; publish results honestly in the README.

### Phase 1: Production backend foundation (Weeks 3–6)

- **T1.1** PostgreSQL + SQLAlchemy/Alembic for datasets, jobs, results, corrections, versions. Remove `state.json`.
- **T1.2** Object storage for uploads and large arrays (S3-compatible; MinIO locally). Results stored as Parquet/NumPy, not JSON.
- **T1.3** Job queue and workers (Celery/RQ + Redis); real cancel, retries, timeouts, memory limits, progress events.
- **T1.4** Authentication (email + OAuth), users, organisations, projects, roles (admin/reviewer/viewer), API keys.
- **T1.5** Security baseline: strict CORS, rate limits, upload size/type checks, safe CSV export, secrets via environment, encryption at rest and in transit, delete-on-request.
- **T1.6** API cleanup: `/v1` versioning, Pydantic schemas on every endpoint, cursor pagination, consistent errors, OpenAPI docs.
- **T1.7** Docker, docker-compose, CI/CD, staging environment, logging, Sentry, metrics dashboards, nightly backups.

### Phase 2: Tabular completeness and scale (Weeks 5–9, overlaps Phase 1)

- **T2.1** `DataAdapter` interface and registry; migrate the current CSV/Parquet loader into it.
- **T2.2** Add all Tier 1 formats (Excel, JSON/JSONL, TSV, Feather, ORC, Avro, SQLite, HDF5, SAS/SPSS/Stata, ARFF, LibSVM, compressed). Encoding/delimiter auto-detection. *Done when:* fixture file for each format passes load → run → export round trip.
- **T2.3** SQL and cloud connectors (Postgres, MySQL, BigQuery, Snowflake, S3, GCS).
- **T2.4** Smarter preprocessing: high-cardinality encoding, date features, ID/constant column detection, text-column detection, sparse matrices.
- **T2.5** Probability calibration, class-imbalance handling, user-selectable models (add LightGBM/CatBoost).
- **T2.6** Duplicate / near-duplicate / conflicting-label detector as a new Signal E.
- **T2.7** Regression and multi-label support (new signals: residual-based, per-label disagreement).
- **T2.8** Scale: Polars/DuckDB, FAISS for neighbors, subsample-then-score strategy. *Target:* 1M rows × 100 features completes in a defined time on a defined machine.
- **T2.9** Explanations per flagged row (signal contributions, nearest conflicting neighbors).

### Phase 3: Other data types (Weeks 8–16)

- **T3.1** Embedding service: pluggable models, batching, GPU/CPU workers, caching, versioned embeddings.
- **T3.2** Text adapter (+ TF-IDF fallback), multi-label text, text review UI with highlighting. Benchmark on a public text set with injected noise (e.g. AG News / IMDB) and one with real noise.
- **T3.3** Image adapter (folder, CSV paths, zip), CLIP/DINOv2 embeddings, thumbnail generation, image review UI (grid, zoom, side-by-side with similar images). Benchmark on CIFAR-10/MNIST-style sets with injected noise plus a real-noise set.
- **T3.4** Document adapter: PDF/DOCX/HTML extraction + OCR, then text pipeline.
- **T3.5** Audio adapter and player/waveform review UI.
- **T3.6** Time-series adapter (windowing, feature extraction) and chart review UI.
- **T3.7** For every modality: add the benchmark table (noise 5/10/20%, priority vs random) to the docs. No modality ships without evidence.
- **T3.8** Label-tool importers/exporters (Label Studio, CVAT first).

### Phase 4: Product experience (Weeks 12–18)

- **T4.1** Dataset preview and column-mapping screen; data-quality warnings.
- **T4.2** Review workflow: assignment, multi-reviewer consensus, comments, shortcuts, undo, progress.
- **T4.3** Version history and diff view (D\_0 vs D\_fixed); export in original format, patch file, PDF audit report.
- **T4.4** Active-learning loop: reviewer decisions re-rank remaining items.
- **T4.5** Real-time updates (SSE/WebSocket), email/Slack notifications.
- **T4.6** Python SDK, CLI, and example notebooks.
- **T4.7** Onboarding, sample datasets, in-app help; accessibility and mobile pass; remove mock layer from production build.
- **T4.8** Frontend unit tests + Playwright end-to-end tests for the core flow (upload → analyse → review → export).

### Phase 5: Launch readiness (Weeks 18–24)

- **T5.1** Load and soak tests; fix top bottlenecks; set per-plan limits.
- **T5.2** Security review: threat model, dependency scan, third-party penetration test.
- **T5.3** Legal: ToS, Privacy Policy, DPA, dataset/dependency license audit, name/trademark check.
- **T5.4** Pricing, metering, Stripe billing, free-tier limits.
- **T5.5** Docs site, API reference, tutorials, demo video, landing page, public benchmark page.
- **T5.6** Closed beta with 10–20 real users; collect feedback; fix top issues; define support and incident process and a status page.
- **T5.7** Public launch (Product Hunt, Hugging Face Space demo, GitHub, blog post, community).

### Phase 6: After launch (v2+)

Video, graph, object detection/segmentation, token-level NLP, medical imaging, geospatial, LLM instruction/preference data, annotator-quality analytics, on-premise/VPC deployment, SSO/SAML, enterprise audit features, public leaderboard of label-error findings.

## 6. Suggested launch scope

| Include in v1 | Delay |
| --- | --- |
| All tabular formats, classification + regression + multi-label | Video, graph, medical, geospatial |
| Text and image classification | Object detection and segmentation |
| Documents via OCR + text | Token-level NER |
| Audio and time series (v1.1 if time is short) | LLM preference data |
| Auth, projects, queue, Postgres, storage, audit trail | SSO/SAML, on-prem |
| Honest benchmarks for every supported data type |  |

## 7. Launch gate checklist

- [ ] No hard-coded or fake metric anywhere in the API or UI
- [ ] Evidence on real label errors, not only synthetic noise
- [ ] Login, per-user data isolation, encryption, delete-my-data
- [ ] Jobs survive restarts; cancel works; failures are visible and retryable
- [ ] Every supported format has a round-trip test (load → analyse → correct → export)
- [ ] A benchmark table exists for every supported modality
- [ ] CI green; end-to-end test of the main flow
- [ ] Security review done; legal documents published
- [ ] Docs, demo, pricing, and support channel live
- [ ] Closed-beta feedback addressed

## 8. Suggested first 10 days

1. Remove the fake numbers (T0.1, T0.2, T0.4).
2. Wire versioning + audit into the API (T0.3).
3. Add CI and fix test layout (T0.5).
4. Design the `DataAdapter` interface on paper (T2.1) so that all later format and modality work follows one pattern.
5. Choose the first non-tabular modality to prove the adapter idea. Text is the cheapest, since embeddings and the review UI are simple.

**Questions that will change this plan:** who is your first customer, and how sensitive is their data (cloud vs on-premise)? Which one or two data types do they care about most? Answers to these should set the order of Phase 3.
