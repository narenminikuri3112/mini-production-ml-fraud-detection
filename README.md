# Mini Production ML System: Real-Time Financial Transaction Fraud Detection

**BITS Pilani — Work Integrated Learning Programmes (WILP) | ML Model Engineering Assignment (Option B)**

An end-to-end, leak-free, production-oriented ML system for real-time credit card fraud detection built on the open-access **ULB European Credit Card Fraud** dataset (`284,807` transactions across 48 hours, `0.1727%` fraud prevalence). Designed around real production constraints: chronological temporal isolation, cost-sensitive threshold tuning (`$150 FN / $10 FP`), serialized artifact provenance, low-latency FastAPI serving with strict Pydantic v2 validation, zero-dependency heuristic fallback under degradation, empirical HTTP latency profiling, and PSI/KS drift detection.

---

## Key Empirical Results (Chronological Holdout & Live Profiling)

| Evaluation Dimension | Metric | Verified Result |
|---|---|---|
| **Leakage Audit** | Pre-split dedup & temporal order | `1,081` exact duplicates removed; `0` cross-split overlap; strict `Time` order verified |
| **Champion Model** | `LightGBM (lgbm_calibrated_w1)` | **ROC-AUC `0.9821`** \| **PR-AUC `0.7972`** \| **Fraud F1 `0.7651`** \| **Precision `76.0%`** \| **Recall `77.0%`** |
| **Business Impact** | Expected Financial Loss (`$150 FN / $10 FP`) | **`75.4%` loss saved** (`$2,730` vs. `$11,100` unmitigated baseline; only `18` false alerts in `56,672` legit txns) |
| **Artifact Footprint** | `artifacts/fraud_pipeline.joblib` | `285.3 KB` compressed joblib pipeline with SHA-256 checksum |
| **Online Latency** | `POST /predict` (300 reqs, E2E HTTP) | **p50 `11.10 ms`** \| **p95 `12.15 ms`** \| **p99 `13.89 ms`** (`88.8 req/s`, SLA `<50 ms`) |
| **Concurrent Load** | `POST /predict` (8x50 = 400 reqs) | `80.7 req/s`, `0` errors (`p95 = 112.78 ms` on 1 worker; scale horizontally with `--workers`) |
| **Batch Throughput** | `POST /predict/batch` (20x250 = 5,000 recs) | **`7,251 records/sec`** (`p50 = 34.32 ms`, `p95 = 35.23 ms`) |
| **Drift Monitoring** | Validation vs. Test Prediction Score PSI | **`0.00744` (`OK`)**; simulated covariate shift reliably triggers `CRITICAL` (`PSI >= 0.25`) |
| **Automated Tests** | `pytest -v` + live edge-case matrix | **`15/15` unit/integration tests passed** + **`6/6` live HTTP edge-case & fallback tests passed** |

---

## Repository Structure

```text
mini-production-ml-system/
├── README.md                     # Quickstart, API examples, reproduction commands & results
├── requirements.txt              # Exact pinned Python 3.12 dependencies (pip freeze)
├── .gitignore                    # Excludes virtual env, cache, and raw downloaded data archive
├── data/
│   └── fetch_data.py             # Credential-free OpenML #1597 ARFF downloader preserving `Time`
├── artifacts/
│   ├── fraud_pipeline.joblib     # Serialized champion leak-free preprocessing + LightGBM pipeline
│   ├── baseline_logreg.joblib    # Serialized Logistic Regression baseline pipeline
│   ├── model_metadata.json       # Hyperparameters, threshold τ*, SHA-256 hash, PSI reference bins
│   ├── evaluation_summary.json   # Chronological holdout metrics, 95% bootstrap CIs, slice analysis
│   ├── drift_report.json         # Empirical PSI & KS drift results (natural vs. simulated shift)
│   └── benchmark_report.json     # Empirical p50/p95/p99 HTTP latency, throughput & edge-case tests
├── src/
│   ├── config.py                 # Centralized paths, USD cost matrix, split & monitoring thresholds
│   ├── data_pipeline.py          # Deduplication, strict chronological 60/20/20 split, stateless FE
│   ├── train.py                  # 5-model comparison, class-weight ablation, artifact export
│   ├── evaluate.py               # Holdout metrics, bootstrap 95% CIs, slice analysis, charts
│   └── monitoring.py             # PSI & two-sample KS drift engine + shift stress test
├── serving/
│   ├── schemas.py                # Strict Pydantic v2 input/output/health/metrics contracts
│   ├── fallback.py               # Zero-dependency deterministic HeuristicFraudScorer
│   └── app.py                    # Production FastAPI app (/health, /predict, /predict/batch, /metrics)
├── benchmark.py                  # Live Uvicorn HTTP latency, concurrency & edge-case profiler
├── tests/
│   ├── test_data_pipeline.py     # Chronological isolation & train-only imputer verification
│   ├── test_schemas.py           # Strict Pydantic validation (negative amounts, NaN/Inf, extra fields)
│   └── test_inference.py         # Endpoint integration, outlier warnings & fault-injected fallback
└── report/
    ├── draw_architecture.py      # Vector-rendered End-to-End System Architecture diagram
    ├── generate_report.py        # Publication-quality 8-page PDF report compiler
    └── charts/                   # High-DPI empirical figures embedded in the PDF report
```

---

## Quickstart & Local Reproduction

### 1. Environment Setup (Pinned Dependencies)

```bash
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt

# macOS / Linux
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 2. Data Ingestion, Training, Evaluation & Drift Checks

```bash
# Fetch open-access ULB Credit Card Fraud ARFF (no API keys required; preserves genuine Time column)
python data/fetch_data.py

# Train 5-model benchmark, tune threshold on chronological validation set, export artifacts
python src/train.py

# Evaluate on untouched chronological Test holdout (56,746 txns), bootstrap CIs, slices & charts
python src/evaluate.py

# Compute empirical PSI & KS drift (natural temporal drift + simulated covariate shift)
python src/monitoring.py
```

### 3. Run Automated Unit/Integration Tests & Live HTTP Benchmarks

```bash
# Execute all 15 unit & integration tests
pytest -v

# Boot local Uvicorn server and run sequential, 8x concurrent, batch & 6 edge-case HTTP tests
python benchmark.py
```

### 4. Start Production FastAPI Service & Sample `curl` Requests

```bash
uvicorn serving.app:app --host 127.0.0.1 --port 8000
```

**Health Check (`GET /health`):**
```bash
curl -s http://127.0.0.1:8000/health
```

**Single Real-Time Transaction Scoring (`POST /predict`):**
```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "txn-demo-001",
    "Time": 145200.0,
    "Amount": 149.95,
    "V1": -1.35, "V2": 1.19, "V3": -1.60, "V4": 3.99, "V5": -0.52,
    "V6": -1.42, "V7": -2.53, "V8": 1.39, "V9": -2.77, "V10": -2.77,
    "V11": 3.20, "V12": -2.89, "V13": -0.59, "V14": -4.28, "V15": 0.38,
    "V16": -1.14, "V17": -2.83, "V18": -0.01, "V19": 0.41, "V20": 0.12,
    "V21": 0.51, "V22": -0.03, "V23": -0.46, "V24": 0.32, "V25": 0.04,
    "V26": 0.17, "V27": 0.26, "V28": -0.14
  }'
```

**Simulate Graceful Degradation to Heuristic Fallback:**
```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -H "X-Simulate-Model-Failure: true" \
  -d '{"transaction_id": "txn-fallback-001", "Time": 145200.0, "Amount": 1.0, "V14": -10.5, "V17": -8.2}'
```

**Operational Telemetry (`GET /metrics`):**
```bash
curl -s http://127.0.0.1:8000/metrics
```

### 5. Regenerate Submission PDF Report with Your Details

```bash
python report/generate_report.py \
  --student-id <YOUR_STUDENT_ID> \
  --student-name "<YOUR_FULL_NAME>" \
  --repo-url "https://github.com/<your-username>/<your-repo-name>"
```
