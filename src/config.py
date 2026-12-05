"""Centralized configuration for training, evaluation, serving, and monitoring."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORT_DIR = PROJECT_ROOT / "report"
CHARTS_DIR = REPORT_DIR / "charts"

DATASET_PATH = DATA_DIR / "creditcard.csv.gz"
OPENML_DATASET_ID = 1597

# Schema definition
V_FEATURES = [f"V{i}" for i in range(1, 29)]
RAW_FEATURES = ["Time"] + V_FEATURES + ["Amount"]
TARGET_COL = "Class"

# Temporal split proportions (strict chronological ordering by Time)
TRAIN_FRAC = 0.60
VAL_FRAC = 0.20
TEST_FRAC = 0.20

# Reproducibility
RANDOM_SEED = 42

# Business cost matrix (USD) for cost-sensitive decision thresholding
# FN: Missed fraudulent transaction (avg chargeback ~$122 + operational investigation ~$28)
# FP: Legitimate transaction falsely blocked/flagged (SMS verification / customer friction / review)
COST_FALSE_NEGATIVE = 150.0
COST_FALSE_POSITIVE = 10.0

# Model artifact paths
CHAMPION_MODEL_PATH = ARTIFACTS_DIR / "fraud_pipeline.joblib"
BASELINE_MODEL_PATH = ARTIFACTS_DIR / "baseline_logreg.joblib"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"
EVALUATION_PATH = ARTIFACTS_DIR / "evaluation_summary.json"
DRIFT_REPORT_PATH = ARTIFACTS_DIR / "drift_report.json"
BENCHMARK_REPORT_PATH = ARTIFACTS_DIR / "benchmark_report.json"

# Operational monitoring thresholds
PSI_WARN_THRESHOLD = 0.10
PSI_CRITICAL_THRESHOLD = 0.25
KS_ALPHA = 0.01
KS_STAT_WARN = 0.05
LATENCY_P95_WARN_MS = 50.0
LATENCY_P95_CRITICAL_MS = 100.0
