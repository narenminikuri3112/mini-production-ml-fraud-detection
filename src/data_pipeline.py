"""Leak-free ingestion, data quality audit, strict temporal splitting, and feature engineering."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src.config import (
    DATASET_PATH,
    RAW_FEATURES,
    TARGET_COL,
    TEST_FRAC,
    TRAIN_FRAC,
    V_FEATURES,
    VAL_FRAC,
)

logger = logging.getLogger(__name__)

ENGINEERED_FEATURES: List[str] = V_FEATURES + [
    "Amount",
    "log_amount",
    "hour_sin",
    "hour_cos",
    "is_zero_amount",
    "v_l2_norm",
    "missing_count",
]


@dataclass
class LeakageAuditReport:
    """Structured audit verifying strict temporal isolation and deduplication."""

    raw_rows: int
    exact_duplicates_removed: int
    clean_rows: int
    missing_values_total: int
    negative_amount_rows: int
    train_rows: int
    val_rows: int
    test_rows: int
    train_fraud_count: int
    val_fraud_count: int
    test_fraud_count: int
    train_fraud_rate: float
    val_fraud_rate: float
    test_fraud_rate: float
    train_time_range: Tuple[float, float]
    val_time_range: Tuple[float, float]
    test_time_range: Tuple[float, float]
    temporal_order_verified: bool
    cross_split_duplicate_overlap: int

    def to_dict(self) -> Dict:
        return asdict(self)


class TransactionFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless row-wise feature engineering transformer.

    Every derived feature depends strictly on a single transaction row, guaranteeing
    zero cross-row look-ahead leakage between training, validation, test, and live serving.
    Raw monotonic `Time` is replaced by cyclic diurnal sin/cos encodings so tree models
    do not overfit to absolute timestamps across the 48-hour collection window.
    """

    def __init__(self) -> None:
        self.feature_names_out_ = list(ENGINEERED_FEATURES)

    def fit(self, X: pd.DataFrame, y=None) -> "TransactionFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=RAW_FEATURES)
        else:
            X = X.copy()

        # Ensure all expected raw columns exist (handles sparse/partial inference inputs)
        for col in RAW_FEATURES:
            if col not in X.columns:
                X[col] = np.nan

        X = X[RAW_FEATURES].apply(pd.to_numeric, errors="coerce")

        # Count missingness before imputation
        missing_count = X[RAW_FEATURES].isna().sum(axis=1).astype(float)

        # Safe numeric values for stateless row-wise derivations
        amount_raw = X["Amount"].astype(float)
        amount_nonneg = amount_raw.clip(lower=0.0)
        log_amount = np.log1p(amount_nonneg)
        is_zero_amount = (amount_raw == 0.0).astype(float)

        # Cyclic diurnal encoding of seconds elapsed (86,400 sec/day)
        time_sec = X["Time"].astype(float)
        day_fraction = np.mod(time_sec, 86400.0) / 86400.0
        hour_sin = np.sin(2.0 * np.pi * day_fraction)
        hour_cos = np.cos(2.0 * np.pi * day_fraction)

        # Row-wise L2 radial distance across PCA components V1..V28 (ignoring NaN)
        v_matrix = X[V_FEATURES].to_numpy(dtype=float)
        v_l2_norm = np.sqrt(np.nansum(np.square(v_matrix), axis=1))
        all_v_nan = np.all(np.isnan(v_matrix), axis=1)
        v_l2_norm[all_v_nan] = np.nan

        out = X[V_FEATURES].copy()
        out["Amount"] = amount_nonneg
        out["log_amount"] = log_amount
        out["hour_sin"] = hour_sin
        out["hour_cos"] = hour_cos
        out["is_zero_amount"] = is_zero_amount
        out["v_l2_norm"] = v_l2_norm
        out["missing_count"] = missing_count

        return out[ENGINEERED_FEATURES]

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.array(self.feature_names_out_, dtype=object)


def build_preprocessing_pipeline(scale_features: bool = False) -> Pipeline:
    """Build a leak-free preprocessing pipeline.

    All stateful estimators (SimpleImputer, RobustScaler) are fitted strictly on X_train
    inside the model Pipeline and only transformed on validation, test, and live inference.
    """
    steps = [
        ("feature_engineer", TransactionFeatureEngineer()),
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_features:
        steps.append(("scaler", RobustScaler()))
    return Pipeline(steps=steps)


def load_raw_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load the dataset from disk, verifying required schema columns."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python data/fetch_data.py` first."
        )
    df = pd.read_csv(path)
    missing = [col for col in RAW_FEATURES + [TARGET_COL] if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")
    return df


def _row_hash_set(df: pd.DataFrame) -> set[str]:
    """Compute stable SHA-1 hashes of rounded raw feature rows to detect cross-split duplicates."""
    rounded = df[RAW_FEATURES].round(6)
    hashes = pd.util.hash_pandas_object(rounded, index=False).astype(str)
    return set(hashes.tolist())


def temporal_train_val_test_split(
    df: pd.DataFrame,
    train_frac: float = TRAIN_FRAC,
    val_frac: float = VAL_FRAC,
    test_frac: float = TEST_FRAC,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, LeakageAuditReport]:
    """Clean, deduplicate, sort chronologically by Time, and split without temporal leakage."""
    if not np.isclose(train_frac + val_frac + test_frac, 1.0):
        raise ValueError("Split fractions must sum to 1.0.")

    raw_rows = len(df)
    missing_values_total = int(df[RAW_FEATURES + [TARGET_COL]].isna().sum().sum())
    negative_amount_rows = int((df["Amount"] < 0).sum())

    # Drop invalid target rows if any exist
    clean_df = df.dropna(subset=[TARGET_COL]).copy()
    clean_df[TARGET_COL] = clean_df[TARGET_COL].astype(int)

    # Remove exact duplicate records before splitting to prevent cross-boundary leakage
    dedup_df = clean_df.drop_duplicates(subset=RAW_FEATURES + [TARGET_COL], keep="first").copy()
    exact_duplicates_removed = raw_rows - len(dedup_df)

    # Strict chronological ordering by Time (stable mergesort preserves original order on ties)
    dedup_df = dedup_df.sort_values(by="Time", ascending=True, kind="mergesort").reset_index(drop=True)

    n = len(dedup_df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    train_df = dedup_df.iloc[:train_end].copy()
    val_df = dedup_df.iloc[train_end:val_end].copy()
    test_df = dedup_df.iloc[val_end:].copy()

    # Leakage verification assertions
    train_max_t = float(train_df["Time"].max())
    val_min_t = float(val_df["Time"].min())
    val_max_t = float(val_df["Time"].max())
    test_min_t = float(test_df["Time"].min())

    temporal_ok = (train_max_t <= val_min_t) and (val_max_t <= test_min_t)
    if not temporal_ok:
        raise RuntimeError(
            f"Temporal leakage detected! Ranges: train_max={train_max_t}, "
            f"val_min={val_min_t}, val_max={val_max_t}, test_min={test_min_t}"
        )

    train_hashes = _row_hash_set(train_df)
    val_hashes = _row_hash_set(val_df)
    test_hashes = _row_hash_set(test_df)
    cross_overlap = (
        len(train_hashes & val_hashes)
        + len(train_hashes & test_hashes)
        + len(val_hashes & test_hashes)
    )

    audit = LeakageAuditReport(
        raw_rows=raw_rows,
        exact_duplicates_removed=exact_duplicates_removed,
        clean_rows=len(dedup_df),
        missing_values_total=missing_values_total,
        negative_amount_rows=negative_amount_rows,
        train_rows=len(train_df),
        val_rows=len(val_df),
        test_rows=len(test_df),
        train_fraud_count=int(train_df[TARGET_COL].sum()),
        val_fraud_count=int(val_df[TARGET_COL].sum()),
        test_fraud_count=int(test_df[TARGET_COL].sum()),
        train_fraud_rate=float(train_df[TARGET_COL].mean()),
        val_fraud_rate=float(val_df[TARGET_COL].mean()),
        test_fraud_rate=float(test_df[TARGET_COL].mean()),
        train_time_range=(float(train_df["Time"].min()), train_max_t),
        val_time_range=(val_min_t, val_max_t),
        test_time_range=(test_min_t, float(test_df["Time"].max())),
        temporal_order_verified=temporal_ok,
        cross_split_duplicate_overlap=cross_overlap,
    )

    logger.info(
        "Temporal split complete | Clean=%d (deduped=%d) | Train=%d (%.4f%%) | Val=%d (%.4f%%) | Test=%d (%.4f%%)",
        audit.clean_rows,
        audit.exact_duplicates_removed,
        audit.train_rows,
        audit.train_fraud_rate * 100,
        audit.val_rows,
        audit.val_fraud_rate * 100,
        audit.test_rows,
        audit.test_fraud_rate * 100,
    )
    return train_df, val_df, test_df, audit


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 digest of a serialized artifact file for provenance tracking."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()
