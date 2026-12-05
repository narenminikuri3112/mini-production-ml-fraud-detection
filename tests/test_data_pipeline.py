"""Unit tests verifying temporal split isolation and leak-free preprocessing."""

import numpy as np
import pandas as pd
import pytest

from src.config import RAW_FEATURES, TARGET_COL
from src.data_pipeline import (
    ENGINEERED_FEATURES,
    TransactionFeatureEngineer,
    build_preprocessing_pipeline,
    temporal_train_val_test_split,
)


def _make_synthetic_df(n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    data = {"Time": np.linspace(0.0, 172800.0, n)}
    for i in range(1, 29):
        data[f"V{i}"] = rng.normal(0.0, 1.0, size=n)
    data["Amount"] = rng.exponential(scale=50.0, size=n)
    data[TARGET_COL] = (rng.random(n) < 0.05).astype(int)
    df = pd.DataFrame(data)
    # Shuffle rows intentionally to verify temporal sorting
    return df.sample(frac=1.0, random_state=7).reset_index(drop=True)


def test_temporal_split_strict_chronological_order():
    df = _make_synthetic_df(300)
    # Inject exact duplicate rows to verify pre-split deduplication
    df = pd.concat([df, df.iloc[:5]], ignore_index=True)

    train_df, val_df, test_df, audit = temporal_train_val_test_split(df)

    assert audit.exact_duplicates_removed == 5
    assert audit.temporal_order_verified is True
    assert audit.cross_split_duplicate_overlap == 0
    assert train_df["Time"].max() <= val_df["Time"].min()
    assert val_df["Time"].max() <= test_df["Time"].min()


def test_feature_engineer_stateless_and_handles_missing():
    df = _make_synthetic_df(10)[RAW_FEATURES]
    df.loc[0, "V14"] = np.nan
    df.loc[0, "Amount"] = 0.0

    fe = TransactionFeatureEngineer()
    out = fe.fit_transform(df)

    assert list(out.columns) == ENGINEERED_FEATURES
    assert out.loc[0, "missing_count"] == 1.0
    assert out.loc[0, "is_zero_amount"] == 1.0
    assert "Time" not in out.columns  # Raw monotonic Time must not leak into model


def test_imputer_fitted_only_on_train():
    df = _make_synthetic_df(100)[RAW_FEATURES]
    train = df.iloc[:60].copy()
    test = df.iloc[60:].copy()
    train["V1"] = 1.0
    test["V1"] = 999.0
    test.loc[test.index[0], "V1"] = np.nan

    pipe = build_preprocessing_pipeline(scale_features=False)
    pipe.fit(train)
    transformed_test = pipe.transform(test)
    # Missing V1 in test must be imputed with training median (1.0), never test median (999.0)
    assert np.isclose(transformed_test[0, 0], 1.0)
