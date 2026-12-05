"""Automated dataset fetcher for the ULB European Credit Card Fraud dataset (OpenML #1597).

Downloads the original ARFF file directly from OpenML so the genuine chronological `Time`
column (which scikit-learn's fetch_openml drops because OpenML tags it as row_id_attribute)
is fully preserved for strict temporal splitting. No API keys or credentials required.
"""

from __future__ import annotations

import io
import logging
import sys
from pathlib import Path

import httpx
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_DIR, DATASET_PATH, RAW_FEATURES, TARGET_COL

OPENML_ARFF_URL = "https://openml.org/data/v1/download/1673544/creditcard.arff"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("fetch_data")


def _parse_arff_to_dataframe(arff_text: str) -> pd.DataFrame:
    """Fast streaming parser for numeric/nominal OpenML ARFF data preserving all columns."""
    columns: list[str] = []
    data_start_idx: int | None = None
    lines = arff_text.splitlines()
    for idx, line in enumerate(lines):
        stripped = line.strip()
        lower = stripped.lower()
        if lower.startswith("@attribute"):
            parts = stripped.split()
            col_name = parts[1].strip("'\"")
            columns.append(col_name)
        elif lower.startswith("@data"):
            data_start_idx = idx + 1
            break

    if data_start_idx is None or not columns:
        raise ValueError("Invalid ARFF format: missing @attribute or @data sections.")

    csv_body = "\n".join(lines[data_start_idx:])
    df = pd.read_csv(io.StringIO(csv_body), header=None, names=columns)
    return df


def fetch_creditcard_dataset(force: bool = False) -> Path:
    """Download and cache the ULB Credit Card Fraud dataset with original Time column."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if DATASET_PATH.exists() and not force:
        logger.info("Dataset already cached at %s", DATASET_PATH)
        return DATASET_PATH

    logger.info("Downloading ULB Credit Card Fraud ARFF from OpenML (%s)...", OPENML_ARFF_URL)
    with httpx.Client(follow_redirects=True, timeout=180.0) as client:
        resp = client.get(OPENML_ARFF_URL)
        resp.raise_for_status()
        arff_text = resp.text

    logger.info("Parsing ARFF payload (%.1f MB)...", len(arff_text) / 1e6)
    df = _parse_arff_to_dataframe(arff_text)

    # Clean quoted nominal labels (e.g., "'0'" / "'1'") and enforce numeric schema
    df[TARGET_COL] = (
        df[TARGET_COL].astype(str).str.strip().str.strip("'\"").astype(int)
    )
    missing_cols = [col for col in RAW_FEATURES if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected feature columns: {missing_cols}")

    df = df[RAW_FEATURES + [TARGET_COL]]
    for col in RAW_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(float)

    fraud_count = int(df[TARGET_COL].sum())
    fraud_rate = fraud_count / len(df)
    logger.info(
        "Validated %d rows x %d columns | Time range: [%.0fs, %.0fs] | Frauds: %d (%.4f%%)",
        len(df),
        df.shape[1],
        df["Time"].min(),
        df["Time"].max(),
        fraud_count,
        fraud_rate * 100.0,
    )

    df.to_csv(DATASET_PATH, index=False, compression="gzip")
    logger.info(
        "Saved compressed dataset to %s (%.2f MB)",
        DATASET_PATH,
        DATASET_PATH.stat().st_size / 1e6,
    )
    return DATASET_PATH


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    fetch_creditcard_dataset(force=force_flag)
