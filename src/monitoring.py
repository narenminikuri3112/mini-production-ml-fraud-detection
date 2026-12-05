"""Operational drift detection engine using Population Stability Index (PSI) and KS tests.

Computes:
1. Natural temporal drift between Training (Hours 0-29) and Test Holdout (Hours 38-48).
2. Prediction score drift between Training/Validation and Test score distributions.
3. Simulated severe covariate shift (e.g., macro-inflation + adversarial fraud behavior shift)
   to verify that alerting thresholds fire accurately.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CHAMPION_MODEL_PATH,
    CHARTS_DIR,
    DRIFT_REPORT_PATH,
    KS_ALPHA,
    KS_STAT_WARN,
    METADATA_PATH,
    PSI_CRITICAL_THRESHOLD,
    PSI_WARN_THRESHOLD,
    RANDOM_SEED,
    RAW_FEATURES,
)
from src.data_pipeline import load_raw_dataset, temporal_train_val_test_split

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("monitoring")


def calculate_psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) using reference decile bins."""
    ref = reference[~np.isnan(reference)]
    cur = current[~np.isnan(current)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    eps = 1e-6
    ref_pct = np.clip(ref_counts / len(ref), eps, None)
    cur_pct = np.clip(cur_counts / len(cur), eps, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def classify_drift_status(psi: float, ks_stat: float, ks_pvalue: float) -> str:
    """Map PSI and KS test statistics to operational alert severity."""
    if psi >= PSI_CRITICAL_THRESHOLD:
        return "CRITICAL"
    if psi >= PSI_WARN_THRESHOLD or (ks_pvalue < KS_ALPHA and ks_stat >= KS_STAT_WARN):
        return "WARNING"
    return "OK"


def evaluate_feature_drift(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    features: List[str],
) -> List[Dict]:
    """Run PSI and two-sample KS tests across monitored features."""
    rows: List[Dict] = []
    for feat in features:
        ref_vals = ref_df[feat].to_numpy(dtype=float)
        cur_vals = cur_df[feat].to_numpy(dtype=float)
        psi = calculate_psi(ref_vals, cur_vals)
        ks_res = ks_2samp(ref_vals, cur_vals)
        status = classify_drift_status(psi, float(ks_res.statistic), float(ks_res.pvalue))
        rows.append(
            {
                "feature": feat,
                "psi": round(psi, 5),
                "ks_stat": round(float(ks_res.statistic), 5),
                "ks_pvalue": float(f"{ks_res.pvalue:.3e}"),
                "ref_mean": round(float(np.nanmean(ref_vals)), 4),
                "cur_mean": round(float(np.nanmean(cur_vals)), 4),
                "status": status,
            }
        )
    return rows


def run_drift_analysis() -> Dict:
    """Compute natural temporal drift and simulated production shift stress test."""
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    df = load_raw_dataset()
    train_df, val_df, test_df, _ = temporal_train_val_test_split(df)

    monitored = ["Amount", "V14", "V17", "V12", "V10", "V4", "V11", "V3", "V7"]

    # 1. Natural temporal drift: Train (0-29h) vs Test (38-48h)
    natural_drift = evaluate_feature_drift(train_df, test_df, monitored)

    # 2. Prediction score drift: Validation vs Test
    pipeline = joblib.load(CHAMPION_MODEL_PATH)
    val_scores = pipeline.predict_proba(val_df[RAW_FEATURES])[:, 1]
    test_scores = pipeline.predict_proba(test_df[RAW_FEATURES])[:, 1]
    score_psi = calculate_psi(val_scores, test_scores)
    score_ks = ks_2samp(val_scores, test_scores)

    # 3. Simulated production covariate shift (inflationary amount surge + PCA sensor drift)
    rng = np.random.default_rng(RANDOM_SEED)
    shifted_df = test_df.copy()
    shifted_df["Amount"] = shifted_df["Amount"] * 1.65 + rng.uniform(10.0, 40.0, size=len(shifted_df))
    shifted_df["V14"] = shifted_df["V14"] - 0.85 + rng.normal(0.0, 0.35, size=len(shifted_df))
    shifted_df["V17"] = shifted_df["V17"] - 0.55 + rng.normal(0.0, 0.25, size=len(shifted_df))
    simulated_drift = evaluate_feature_drift(train_df, shifted_df, monitored)

    # Generate Drift Comparison Chart
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, ax = plt.subplots(figsize=(8.8, 3.8), dpi=220)
    x = np.arange(len(monitored))
    width = 0.36
    nat_psi = [r["psi"] for r in natural_drift]
    sim_psi = [r["psi"] for r in simulated_drift]

    ax.bar(x - width / 2, nat_psi, width, label="Natural Temporal Drift (Train vs Test)", color="#2563EB")
    ax.bar(x + width / 2, sim_psi, width, label="Simulated Covariate Shift (Stress Test)", color="#DC2626", alpha=0.85)
    ax.axhline(PSI_WARN_THRESHOLD, color="#D97706", linestyle="--", linewidth=1.4, label=f"Warning Threshold (PSI={PSI_WARN_THRESHOLD})")
    ax.axhline(PSI_CRITICAL_THRESHOLD, color="#991B1B", linestyle=":", linewidth=1.6, label=f"Critical Retrain Trigger (PSI={PSI_CRITICAL_THRESHOLD})")

    ax.set_xticks(x)
    ax.set_xticklabels(monitored)
    ax.set_ylabel("Population Stability Index (PSI)")
    ax.set_title("Feature Drift Monitoring: Natural 48h Holdout vs. Simulated Covariate Shift")
    ax.legend(loc="upper right", frameon=True, fontsize=8.2)
    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "drift_psi_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    report = {
        "thresholds": {
            "psi_warn": PSI_WARN_THRESHOLD,
            "psi_critical": PSI_CRITICAL_THRESHOLD,
            "ks_alpha": KS_ALPHA,
            "ks_stat_warn": KS_STAT_WARN,
        },
        "natural_temporal_drift": natural_drift,
        "prediction_score_drift": {
            "psi": round(score_psi, 5),
            "ks_stat": round(float(score_ks.statistic), 5),
            "ks_pvalue": float(f"{score_ks.pvalue:.3e}"),
            "status": classify_drift_status(score_psi, float(score_ks.statistic), float(score_ks.pvalue)),
        },
        "simulated_shift_stress_test": simulated_drift,
    }
    DRIFT_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved drift monitoring report to %s (Score PSI=%.5f)", DRIFT_REPORT_PATH, score_psi)
    return report


if __name__ == "__main__":
    run_drift_analysis()
