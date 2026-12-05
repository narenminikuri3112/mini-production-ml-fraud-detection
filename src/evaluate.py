"""Comprehensive offline evaluation, bootstrap CIs, slice error analysis, and charts.

Evaluates all trained models on the strictly untouched chronological Test partition (final 20%),
ties metrics directly to USD financial loss, computes 95% bootstrap confidence intervals,
performs amount-tier and diurnal slice analysis, and generates publication-ready charts.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from serving.fallback import HeuristicFraudScorer
from src.config import (
    ARTIFACTS_DIR,
    BASELINE_MODEL_PATH,
    CHAMPION_MODEL_PATH,
    CHARTS_DIR,
    COST_FALSE_NEGATIVE,
    COST_FALSE_POSITIVE,
    EVALUATION_PATH,
    METADATA_PATH,
    RANDOM_SEED,
    RAW_FEATURES,
    TARGET_COL,
)
from src.data_pipeline import load_raw_dataset, temporal_train_val_test_split

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("evaluate")


def recall_at_precision(y_true: np.ndarray, y_prob: np.ndarray, min_precision: float = 0.80) -> float:
    """Maximum recall achievable while maintaining at least `min_precision`."""
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    valid = prec >= min_precision
    if not np.any(valid):
        return 0.0
    return float(np.max(rec[valid]))


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    amounts: np.ndarray,
    threshold: float,
    cost_fn: float = COST_FALSE_NEGATIVE,
    cost_fp: float = COST_FALSE_POSITIVE,
) -> Dict:
    """Compute comprehensive imbalanced classification and business-cost metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    # Standard fixed unit cost model
    total_cost = float(fn * cost_fn + fp * cost_fp)
    baseline_no_model_cost = float(int(np.sum(y_true == 1)) * cost_fn)
    cost_savings = baseline_no_model_cost - total_cost
    cost_savings_pct = (cost_savings / baseline_no_model_cost * 100.0) if baseline_no_model_cost > 0 else 0.0

    # Transaction-value-aware monetary loss (missed fraud loses actual Amount + $28 op fee; FP loses $10)
    missed_fraud_mask = (y_true == 1) & (y_pred == 0)
    caught_fraud_mask = (y_true == 1) & (y_pred == 1)
    dollar_fraud_prevented = float(np.sum(amounts[caught_fraud_mask]))
    dollar_fraud_missed = float(np.sum(amounts[missed_fraud_mask]))
    dollar_fraud_total = dollar_fraud_prevented + dollar_fraud_missed
    dollar_recovery_rate = (dollar_fraud_prevented / dollar_fraud_total * 100.0) if dollar_fraud_total > 0 else 0.0

    return {
        "threshold": round(float(threshold), 6),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 5),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 5),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 5),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 5),
        "f1_fraud": round(float(f1_score(y_true, y_pred, zero_division=0)), 5),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 5),
        "recall_at_80p": round(recall_at_precision(y_true, y_prob, 0.80), 5),
        "recall_at_90p": round(recall_at_precision(y_true, y_prob, 0.90), 5),
        "raw_accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
        "brier_score": round(float(brier_score_loss(y_true, np.clip(y_prob, 0.0, 1.0))), 6),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "expected_business_cost_usd": round(total_cost, 2),
        "no_model_cost_usd": round(baseline_no_model_cost, 2),
        "cost_savings_usd": round(cost_savings, 2),
        "cost_savings_pct": round(cost_savings_pct, 2),
        "fraud_dollars_prevented": round(dollar_fraud_prevented, 2),
        "fraud_dollars_missed": round(dollar_fraud_missed, 2),
        "dollar_recovery_rate_pct": round(dollar_recovery_rate, 2),
    }


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    n_bootstrap: int = 500,
    seed: int = RANDOM_SEED,
) -> Dict[str, Tuple[float, float]]:
    """Compute 95% stratified bootstrap confidence intervals for PR-AUC and F1 on test set."""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    pr_aucs = []
    f1s = []
    for _ in range(n_bootstrap):
        b_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        b_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([b_pos, b_neg])
        yt = y_true[idx]
        yp = y_prob[idx]
        pr_aucs.append(average_precision_score(yt, yp))
        f1s.append(f1_score(yt, (yp >= threshold).astype(int), zero_division=0))

    return {
        "pr_auc_95_ci": (round(float(np.percentile(pr_aucs, 2.5)), 4), round(float(np.percentile(pr_aucs, 97.5)), 4)),
        "f1_fraud_95_ci": (round(float(np.percentile(f1s, 2.5)), 4), round(float(np.percentile(f1s, 97.5)), 4)),
    }


def slice_error_analysis(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> List[Dict]:
    """Evaluate champion performance across transaction amount tiers and diurnal slices."""
    y_pred = (y_prob >= threshold).astype(int)
    amounts = test_df["Amount"].to_numpy()
    hours = (test_df["Time"].to_numpy() % 86400.0) / 3600.0

    slices = [
        ("Amount < $10 (Micro)", amounts < 10.0),
        ("Amount $10 - $100", (amounts >= 10.0) & (amounts < 100.0)),
        ("Amount $100 - $500", (amounts >= 100.0) & (amounts < 500.0)),
        ("Amount >= $500 (High)", amounts >= 500.0),
        ("Night Window (00:00-06:00)", hours < 6.0),
        ("Daytime Window (06:00-24:00)", hours >= 6.0),
    ]

    results = []
    for label, mask in slices:
        n_rows = int(np.sum(mask))
        n_fraud = int(np.sum(y_true[mask] == 1))
        if n_rows == 0:
            continue
        yt, yp, y_hat = y_true[mask], y_prob[mask], y_pred[mask]
        tp = int(np.sum((yt == 1) & (y_hat == 1)))
        fp = int(np.sum((yt == 0) & (y_hat == 1)))
        fn = int(np.sum((yt == 1) & (y_hat == 0)))
        pr_auc = float(average_precision_score(yt, yp)) if n_fraud > 0 else float("nan")
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        results.append(
            {
                "slice": label,
                "transactions": n_rows,
                "frauds": n_fraud,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "pr_auc": None if np.isnan(pr_auc) else round(pr_auc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            }
        )
    return results


def _generate_charts(
    y_test: np.ndarray,
    model_probs: Dict[str, np.ndarray],
    champion_metrics: Dict,
    val_y: np.ndarray,
    val_champion_prob: np.ndarray,
    champion_tau: float,
    top_importances: List[Dict],
) -> None:
    """Create crisp, high-DPI publication charts for the technical report."""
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

    palette = {
        "LightGBM (Champion)": "#1D4ED8",
        "Random Forest": "#059669",
        "Logistic Regression": "#D97706",
        "Heuristic Rule (Fallback)": "#7C3AED",
        "Dummy Prior": "#6B7280",
    }

    # 1. Precision-Recall Curves + Business Cost Curve (2-panel figure)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=220)
    for name, probs in model_probs.items():
        prec, rec, _ = precision_recall_curve(y_test, probs)
        ap = average_precision_score(y_test, probs)
        lw = 2.4 if "Champion" in name else 1.5
        ls = "--" if "Dummy" in name else "-"
        ax1.plot(rec, prec, label=f"{name} (AP={ap:.3f})", color=palette[name], linewidth=lw, linestyle=ls)

    ax1.set_title("Test-Set Precision-Recall Curves (Chronological Holdout)")
    ax1.set_xlabel("Recall (Fraud Capture Rate)")
    ax1.set_ylabel("Precision (Alert Accuracy)")
    ax1.set_xlim(0.0, 1.02)
    ax1.set_ylim(0.0, 1.05)
    ax1.legend(loc="lower left", frameon=True, fontsize=8.2)

    # Panel 2: Expected Business Cost vs Decision Threshold (Validation + Test)
    taus = np.linspace(0.02, 0.98, 120)
    val_costs = []
    test_costs = []
    test_probs_champ = model_probs["LightGBM (Champion)"]
    for t in taus:
        fn_v = np.sum((val_y == 1) & (val_champion_prob < t))
        fp_v = np.sum((val_y == 0) & (val_champion_prob >= t))
        val_costs.append((fn_v * COST_FALSE_NEGATIVE + fp_v * COST_FALSE_POSITIVE) / 1000.0)

        fn_t = np.sum((y_test == 1) & (test_probs_champ < t))
        fp_t = np.sum((y_test == 0) & (test_probs_champ >= t))
        test_costs.append((fn_t * COST_FALSE_NEGATIVE + fp_t * COST_FALSE_POSITIVE) / 1000.0)

    ax2.plot(taus, val_costs, label="Validation Split Cost ($K)", color="#0F766E", linewidth=2.0)
    ax2.plot(taus, test_costs, label="Test Holdout Cost ($K)", color="#1D4ED8", linewidth=2.0, linestyle="-.")
    ax2.axvline(champion_tau, color="#DC2626", linestyle="--", linewidth=1.6, label=f"Selected $\\tau^*$ = {champion_tau:.3f}")
    ax2.set_title("Cost-Sensitive Threshold Tuning (USD 150 FN / USD 10 FP)")
    ax2.set_xlabel("Decision Threshold ($\\tau$)")
    ax2.set_ylabel("Total Expected Loss ($ Thousands)")
    ax2.legend(loc="upper right", frameon=True, fontsize=8.2)

    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "pr_and_cost_curves.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 2. Confusion Matrix + Top-12 Feature Importances (2-panel figure)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1), dpi=220, gridspec_kw={"width_ratios": [1.0, 1.35]})
    cm = champion_metrics["confusion_matrix"]
    matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    im = ax1.imshow(np.log1p(matrix), cmap="Blues")
    labels = [["True Neg\n(Legit Pass)", "False Pos\n(False Alert)"], ["False Neg\n(Missed Fraud)", "True Pos\n(Caught Fraud)"]]
    for i in range(2):
        for j in range(2):
            val = matrix[i, j]
            color = "white" if (i == 0 and j == 0) else "#111827"
            ax1.text(j, i, f"{labels[i][j]}\n{val:,}", ha="center", va="center", color=color, fontsize=9, fontweight="bold")
    ax1.set_xticks([0, 1])
    ax1.set_yticks([0, 1])
    ax1.set_xticklabels(["Predicted Legit", "Predicted Fraud"])
    ax1.set_yticklabels(["Actual Legit", "Actual Fraud"])
    ax1.set_title(f"Champion Confusion Matrix (Test, $\\tau^*$={champion_tau:.3f})")
    ax1.grid(False)

    top12 = top_importances[:12][::-1]
    feats = [d["feature"] for d in top12]
    gains = [d["gain_pct"] for d in top12]
    colors = ["#0EA5E9" if f in {"log_amount", "Amount", "v_l2_norm", "hour_sin", "hour_cos"} else "#1D4ED8" for f in feats]
    ax2.barh(feats, gains, color=colors, edgecolor="none", height=0.68)
    ax2.set_title("LightGBM Champion: Top 12 Features (% Total Gain)")
    ax2.set_xlabel("Share of Split Gain (%)")
    for idx, g in enumerate(gains):
        ax2.text(g + 0.3, idx, f"{g:.1f}%", va="center", fontsize=8)

    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "cm_and_importance.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 3. Calibration Curve (Reliability Diagram)
    fig, ax = plt.subplots(figsize=(5.4, 3.6), dpi=220)
    for name in ["LightGBM (Champion)", "Random Forest", "Logistic Regression"]:
        prob_true, prob_pred = calibration_curve(y_test, model_probs[name], n_bins=10, strategy="quantile")
        brier = brier_score_loss(y_test, model_probs[name])
        ax.plot(prob_pred, prob_true, marker="o", linewidth=1.8, markersize=4, color=palette[name], label=f"{name} (Brier={brier:.5f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect Calibration")
    ax.set_title("Test-Set Probability Calibration (Quantile Bins)")
    ax.set_xlabel("Mean Predicted Fraud Probability")
    ax.set_ylabel("Empirical Fraud Fraction")
    ax.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "calibration_curve.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    logger.info("Saved evaluation charts to %s", CHARTS_DIR)


def run_evaluation() -> Dict:
    """Evaluate all models on the untouched chronological test split and save summary JSON."""
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    thresholds = metadata["baseline_thresholds"]

    df = load_raw_dataset()
    train_df, val_df, test_df, _ = temporal_train_val_test_split(df)

    X_train, y_train = train_df[RAW_FEATURES], train_df[TARGET_COL].to_numpy()
    X_val, y_val = val_df[RAW_FEATURES], val_df[TARGET_COL].to_numpy()
    X_test, y_test = test_df[RAW_FEATURES], test_df[TARGET_COL].to_numpy()
    test_amounts = test_df["Amount"].to_numpy()

    # Load serialized models
    lgbm_pipe = joblib.load(CHAMPION_MODEL_PATH)
    logreg_pipe = joblib.load(BASELINE_MODEL_PATH)
    rf_pipe = joblib.load(ARTIFACTS_DIR / "random_forest.joblib")
    heuristic = HeuristicFraudScorer()
    dummy = DummyClassifier(strategy="prior").fit(X_train, y_train)

    model_probs = {
        "Dummy Prior": dummy.predict_proba(X_test)[:, 1],
        "Heuristic Rule (Fallback)": heuristic.predict_proba_df(X_test),
        "Logistic Regression": logreg_pipe.predict_proba(X_test)[:, 1],
        "Random Forest": rf_pipe.predict_proba(X_test)[:, 1],
        "LightGBM (Champion)": lgbm_pipe.predict_proba(X_test)[:, 1],
    }

    model_thresholds = {
        "Dummy Prior": 0.5,
        "Heuristic Rule (Fallback)": thresholds["heuristic_rule"],
        "Logistic Regression": thresholds["logistic_regression"],
        "Random Forest": thresholds["random_forest"],
        "LightGBM (Champion)": thresholds["lightgbm_champion"],
    }

    test_metrics: Dict[str, Dict] = {}
    for name, probs in model_probs.items():
        tau = model_thresholds[name]
        metrics = evaluate_predictions(y_test, probs, test_amounts, tau)
        if name != "Dummy Prior":
            metrics["bootstrap_95_ci"] = bootstrap_metric_ci(y_test, probs, tau, n_bootstrap=500)
        test_metrics[name] = metrics
        logger.info(
            "TEST %-26s | PR-AUC=%.4f | ROC-AUC=%.4f | F1=%.4f | P=%.3f | R=%.3f | Cost=$%7.0f (Saves %.1f%%)",
            name,
            metrics["pr_auc"],
            metrics["roc_auc"],
            metrics["f1_fraud"],
            metrics["precision"],
            metrics["recall"],
            metrics["expected_business_cost_usd"],
            metrics["cost_savings_pct"],
        )

    champion_probs = model_probs["LightGBM (Champion)"]
    champion_tau = model_thresholds["LightGBM (Champion)"]
    slices = slice_error_analysis(test_df, y_test, champion_probs, champion_tau)

    val_champion_prob = lgbm_pipe.predict_proba(X_val)[:, 1]
    _generate_charts(
        y_test=y_test,
        model_probs=model_probs,
        champion_metrics=test_metrics["LightGBM (Champion)"],
        val_y=y_val,
        val_champion_prob=val_champion_prob,
        champion_tau=champion_tau,
        top_importances=metadata["top_feature_importances"],
    )

    summary = {
        "test_set_rows": int(len(test_df)),
        "test_set_frauds": int(y_test.sum()),
        "test_set_fraud_rate": round(float(y_test.mean()), 6),
        "test_set_total_fraud_dollars": round(float(np.sum(test_amounts[y_test == 1])), 2),
        "models": test_metrics,
        "champion_slice_analysis": slices,
    }
    EVALUATION_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved full evaluation report to %s", EVALUATION_PATH)
    return summary


if __name__ == "__main__":
    run_evaluation()
