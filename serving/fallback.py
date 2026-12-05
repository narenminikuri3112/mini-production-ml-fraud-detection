"""Deterministic heuristic fraud detector used both as an interpretable baseline
and as the production fallback scorer under ML model degradation or failure.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd


class HeuristicFraudScorer:
    """Zero-dependency, sub-millisecond rule-based fraud risk scorer.

    Combines established high-signal PCA anomaly directions (negative excursions in
    V14, V17, V12, V10 and positive excursion in V4) with a card-testing indicator
    (zero-value authorization with anomaly excursion). Missing features safely default
    to 0.0 (the PCA mean).
    """

    DEFAULT_THRESHOLD: float = 0.50

    @staticmethod
    def _safe_float(val: Optional[float]) -> float:
        if val is None:
            return 0.0
        try:
            f = float(val)
            if math.isnan(f) or math.isinf(f):
                return 0.0
            return f
        except (TypeError, ValueError):
            return 0.0

    def score_single(self, record: Dict[str, Optional[float]]) -> float:
        """Return calibrated-like heuristic fraud risk score in (0, 1) for one transaction."""
        v14 = self._safe_float(record.get("V14"))
        v17 = self._safe_float(record.get("V17"))
        v12 = self._safe_float(record.get("V12"))
        v10 = self._safe_float(record.get("V10"))
        v4 = self._safe_float(record.get("V4"))
        amount = max(0.0, self._safe_float(record.get("Amount")))

        # Negative excursions on V14/V17/V12/V10 and positive excursion on V4 drive risk
        logit = (
            -4.60
            + 0.42 * max(0.0, -v14)
            + 0.34 * max(0.0, -v17)
            + 0.28 * max(0.0, -v12)
            + 0.18 * max(0.0, -v10)
            + 0.14 * max(0.0, v4)
        )

        # Card-testing pattern: $0 authorization accompanied by anomalous PCA shift
        if amount == 0.0 and (v14 < -3.0 or v17 < -2.0):
            logit += 0.45

        logit = max(-30.0, min(30.0, logit))
        return 1.0 / (1.0 + math.exp(-logit))

    def predict_proba_df(self, df: pd.DataFrame) -> np.ndarray:
        """Vectorized heuristic scoring for offline baseline evaluation."""
        v14 = np.nan_to_num(df["V14"].to_numpy(dtype=float), nan=0.0)
        v17 = np.nan_to_num(df["V17"].to_numpy(dtype=float), nan=0.0)
        v12 = np.nan_to_num(df["V12"].to_numpy(dtype=float), nan=0.0)
        v10 = np.nan_to_num(df["V10"].to_numpy(dtype=float), nan=0.0)
        v4 = np.nan_to_num(df["V4"].to_numpy(dtype=float), nan=0.0)
        amount = np.clip(np.nan_to_num(df["Amount"].to_numpy(dtype=float), nan=0.0), 0.0, None)

        logit = (
            -4.60
            + 0.42 * np.maximum(0.0, -v14)
            + 0.34 * np.maximum(0.0, -v17)
            + 0.28 * np.maximum(0.0, -v12)
            + 0.18 * np.maximum(0.0, -v10)
            + 0.14 * np.maximum(0.0, v4)
        )
        card_test_mask = (amount == 0.0) & ((v14 < -3.0) | (v17 < -2.0))
        logit = np.where(card_test_mask, logit + 0.45, logit)
        logit = np.clip(logit, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-logit))

    def score_batch(self, records: Iterable[Dict[str, Optional[float]]]) -> List[float]:
        """Score an iterable of transaction dictionaries."""
        return [self.score_single(rec) for rec in records]
