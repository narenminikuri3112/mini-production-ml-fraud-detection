"""End-to-end model training, baseline comparison, threshold tuning, and artifact serialization.

Trains and compares five approaches on identical chronological splits:
1. Prior / Dummy Classifier (illustrates why raw accuracy fails under 0.17% prevalence)
2. Deterministic Heuristic Rule Scorer (interpretable baseline & production fallback)
3. Regularized Logistic Regression (linear class-weighted ML baseline)
4. Balanced Random Forest (non-linear bagging benchmark)
5. Class-Weighted LightGBM (tuned via validation PR-AUC + cost-sensitive threshold selection)
"""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from serving.fallback import HeuristicFraudScorer
from src.config import (
    ARTIFACTS_DIR,
    BASELINE_MODEL_PATH,
    CHAMPION_MODEL_PATH,
    COST_FALSE_NEGATIVE,
    COST_FALSE_POSITIVE,
    METADATA_PATH,
    RANDOM_SEED,
    RAW_FEATURES,
    TARGET_COL,
)
from src.data_pipeline import (
    ENGINEERED_FEATURES,
    build_preprocessing_pipeline,
    compute_file_sha256,
    load_raw_dataset,
    temporal_train_val_test_split,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("train")


def find_optimal_cost_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cost_fn: float = COST_FALSE_NEGATIVE,
    cost_fp: float = COST_FALSE_POSITIVE,
) -> Tuple[float, Dict[str, float]]:
    """Select decision threshold strictly on validation set to minimize expected financial loss."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5, {"val_expected_cost": float("inf"), "val_f1": 0.0}

    # Evaluate candidate thresholds across quantile grid + PR curve breakpoints (fast & exact)
    cand_thresholds = np.unique(
        np.concatenate([thresholds[:: max(1, len(thresholds) // 500)], np.linspace(0.01, 0.99, 199)])
    )
    best_thresh = 0.5
    best_cost = float("inf")
    best_stats: Dict[str, float] = {}

    y_true_bool = y_true.astype(bool)
    for tau in cand_thresholds:
        preds = y_prob >= tau
        fn = int(np.sum(y_true_bool & ~preds))
        fp = int(np.sum(~y_true_bool & preds))
        tp = int(np.sum(y_true_bool & preds))
        cost = fn * cost_fn + fp * cost_fp
        if cost < best_cost:
            best_cost = cost
            best_thresh = float(tau)
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            best_stats = {
                "val_expected_cost": float(cost),
                "val_precision": float(prec),
                "val_recall": float(rec),
                "val_f1": float(f1),
                "val_tp": tp,
                "val_fp": fp,
                "val_fn": fn,
            }

    return best_thresh, best_stats


def _compute_reference_drift_stats(train_df: pd.DataFrame, monitor_cols: List[str]) -> Dict[str, Dict]:
    """Store quantile bin edges and reference proportions from training set for live PSI monitoring."""
    stats: Dict[str, Dict] = {}
    for col in monitor_cols:
        series = train_df[col].dropna().to_numpy(dtype=float)
        # 10-bin decile edges using unique quantiles
        quantiles = np.linspace(0.0, 1.0, 11)
        edges = np.unique(np.quantile(series, quantiles))
        if len(edges) < 3:
            edges = np.linspace(float(series.min()), float(series.max()) + 1e-6, 6)
        edges[0] = -np.inf
        edges[-1] = np.inf
        counts, _ = np.histogram(series, bins=edges)
        props = (counts / max(len(series), 1)).tolist()
        stats[col] = {
            "bin_edges": [None if np.isinf(e) else float(e) for e in edges],
            "expected_proportions": [float(p) for p in props],
            "train_mean": float(np.mean(series)),
            "train_std": float(np.std(series)),
            "train_median": float(np.median(series)),
            "train_p99": float(np.quantile(series, 0.99)),
        }
    return stats


def train_and_export() -> Dict:
    """Run full leak-free training workflow and serialize artifacts."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_raw_dataset()
    train_df, val_df, test_df, audit = temporal_train_val_test_split(df)

    X_train, y_train = train_df[RAW_FEATURES], train_df[TARGET_COL].to_numpy()
    X_val, y_val = val_df[RAW_FEATURES], val_df[TARGET_COL].to_numpy()

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    raw_imbalance_ratio = neg_count / max(pos_count, 1)
    logger.info("Training class ratio (neg:pos) = %.1f : 1 (%d frauds)", raw_imbalance_ratio, pos_count)

    training_timings: Dict[str, float] = {}
    val_leaderboard: Dict[str, Dict] = {}

    # ------------------------------------------------------------------
    # 1. Dummy Majority Baseline
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    dummy = DummyClassifier(strategy="prior")
    dummy.fit(X_train, y_train)
    dummy_val_prob = dummy.predict_proba(X_val)[:, 1]
    training_timings["dummy_prior"] = round(time.perf_counter() - t0, 3)
    val_leaderboard["dummy_prior"] = {
        "val_pr_auc": float(average_precision_score(y_val, dummy_val_prob)),
        "val_roc_auc": float(roc_auc_score(y_val, dummy_val_prob)),
        "threshold": 0.5,
    }

    # ------------------------------------------------------------------
    # 2. Heuristic Rule Baseline (Zero-ML interpretable & fallback engine)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    heuristic = HeuristicFraudScorer()
    heur_val_prob = heuristic.predict_proba_df(X_val)
    heur_tau, heur_cost_stats = find_optimal_cost_threshold(y_val, heur_val_prob)
    training_timings["heuristic_rule"] = round(time.perf_counter() - t0, 3)
    val_leaderboard["heuristic_rule"] = {
        "val_pr_auc": float(average_precision_score(y_val, heur_val_prob)),
        "val_roc_auc": float(roc_auc_score(y_val, heur_val_prob)),
        "threshold": heur_tau,
        **heur_cost_stats,
    }
    logger.info(
        "Heuristic Rule | Val PR-AUC=%.4f | Val ROC-AUC=%.4f | Val Cost=$%.0f",
        val_leaderboard["heuristic_rule"]["val_pr_auc"],
        val_leaderboard["heuristic_rule"]["val_roc_auc"],
        heur_cost_stats["val_expected_cost"],
    )

    # ------------------------------------------------------------------
    # 3. Regularized Logistic Regression Baseline (Class-Weighted)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    logreg_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessing_pipeline(scale_features=True)),
            (
                "classifier",
                LogisticRegression(
                    C=0.5,
                    class_weight="balanced",
                    max_iter=500,
                    solver="lbfgs",
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )
    logreg_pipe.fit(X_train, y_train)
    logreg_val_prob = logreg_pipe.predict_proba(X_val)[:, 1]
    logreg_tau, logreg_cost_stats = find_optimal_cost_threshold(y_val, logreg_val_prob)
    training_timings["logistic_regression"] = round(time.perf_counter() - t0, 3)
    val_leaderboard["logistic_regression"] = {
        "val_pr_auc": float(average_precision_score(y_val, logreg_val_prob)),
        "val_roc_auc": float(roc_auc_score(y_val, logreg_val_prob)),
        "threshold": logreg_tau,
        **logreg_cost_stats,
    }
    logger.info(
        "Logistic Regression | Val PR-AUC=%.4f | Val ROC-AUC=%.4f | Val Cost=$%.0f | tau=%.4f",
        val_leaderboard["logistic_regression"]["val_pr_auc"],
        val_leaderboard["logistic_regression"]["val_roc_auc"],
        logreg_cost_stats["val_expected_cost"],
        logreg_tau,
    )

    # ------------------------------------------------------------------
    # 4. Balanced Random Forest Benchmark
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    rf_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessing_pipeline(scale_features=False)),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=150,
                    max_depth=12,
                    min_samples_leaf=4,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )
    rf_pipe.fit(X_train, y_train)
    rf_val_prob = rf_pipe.predict_proba(X_val)[:, 1]
    rf_tau, rf_cost_stats = find_optimal_cost_threshold(y_val, rf_val_prob)
    training_timings["random_forest"] = round(time.perf_counter() - t0, 3)
    val_leaderboard["random_forest"] = {
        "val_pr_auc": float(average_precision_score(y_val, rf_val_prob)),
        "val_roc_auc": float(roc_auc_score(y_val, rf_val_prob)),
        "threshold": rf_tau,
        **rf_cost_stats,
    }
    logger.info(
        "Random Forest | Val PR-AUC=%.4f | Val ROC-AUC=%.4f | Val Cost=$%.0f | tau=%.4f",
        val_leaderboard["random_forest"]["val_pr_auc"],
        val_leaderboard["random_forest"]["val_roc_auc"],
        rf_cost_stats["val_expected_cost"],
        rf_tau,
    )

    # ------------------------------------------------------------------
    # 5. LightGBM Champion Tuning (Early-Stopped Class-Weight Ablation, No SMOTE)
    # ------------------------------------------------------------------
    # Compare unweighted (threshold-tuned) vs dampened vs exact cost-ratio vs heavy weighting,
    # using validation early stopping on Average Precision to prevent overfitting the 342 frauds.
    candidate_configs = [
        {
            "name": "lgbm_calibrated_w1",
            "scale_pos_weight": 1.0,
            "num_leaves": 15,
            "max_depth": 5,
            "learning_rate": 0.03,
            "n_estimators": 600,
            "min_child_samples": 30,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
        },
        {
            "name": "lgbm_dampened_w5",
            "scale_pos_weight": 5.0,
            "num_leaves": 15,
            "max_depth": 5,
            "learning_rate": 0.03,
            "n_estimators": 600,
            "min_child_samples": 30,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
        },
        {
            "name": "lgbm_cost_ratio_w15",
            "scale_pos_weight": float(COST_FALSE_NEGATIVE / COST_FALSE_POSITIVE),
            "num_leaves": 15,
            "max_depth": 5,
            "learning_rate": 0.03,
            "n_estimators": 600,
            "min_child_samples": 40,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.75,
            "reg_alpha": 2.0,
            "reg_lambda": 10.0,
        },
        {
            "name": "lgbm_heavy_w50",
            "scale_pos_weight": 50.0,
            "num_leaves": 15,
            "max_depth": 5,
            "learning_rate": 0.03,
            "n_estimators": 600,
            "min_child_samples": 40,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_alpha": 2.0,
            "reg_lambda": 10.0,
        },
    ]

    # Fit shared leak-free preprocessor strictly on X_train once for clean early-stopping eval_set
    shared_prep = build_preprocessing_pipeline(scale_features=False)
    X_train_proc = shared_prep.fit_transform(X_train)
    X_val_proc = shared_prep.transform(X_val)

    best_lgbm_pipe = None
    best_lgbm_cfg = None
    best_lgbm_pr_auc = -1.0
    best_lgbm_tau = 0.5
    best_lgbm_stats: Dict[str, float] = {}
    lgbm_tuning_results: List[Dict] = []

    t_lgb_start = time.perf_counter()
    for cfg in candidate_configs:
        params = {k: v for k, v in cfg.items() if k != "name"}
        clf = lgb.LGBMClassifier(
            objective="binary",
            random_state=RANDOM_SEED,
            n_jobs=-1,
            verbose=-1,
            **params,
        )
        clf.fit(
            X_train_proc,
            y_train,
            eval_set=[(X_val_proc, y_val)],
            eval_metric="average_precision",
            callbacks=[lgb.early_stopping(stopping_rounds=45, verbose=False)],
        )
        pipe = Pipeline(steps=[("preprocessor", shared_prep), ("classifier", clf)])
        val_prob = pipe.predict_proba(X_val)[:, 1]
        pr_auc = float(average_precision_score(y_val, val_prob))
        roc_auc = float(roc_auc_score(y_val, val_prob))
        tau, cost_stats = find_optimal_cost_threshold(y_val, val_prob)

        res = {
            "config_name": cfg["name"],
            "scale_pos_weight": cfg["scale_pos_weight"],
            "best_iteration": int(getattr(clf, "best_iteration_", params["n_estimators"]) or params["n_estimators"]),
            "num_leaves": cfg["num_leaves"],
            "max_depth": cfg["max_depth"],
            "val_pr_auc": pr_auc,
            "val_roc_auc": roc_auc,
            "threshold": tau,
            **cost_stats,
        }
        lgbm_tuning_results.append(res)
        logger.info(
            "Candidate %-22s (iter=%3d) | Val PR-AUC=%.4f | Val ROC-AUC=%.4f | Val Cost=$%.0f | tau=%.4f",
            cfg["name"],
            res["best_iteration"],
            pr_auc,
            roc_auc,
            cost_stats["val_expected_cost"],
            tau,
        )

        if pr_auc > best_lgbm_pr_auc:
            best_lgbm_pr_auc = pr_auc
            best_lgbm_pipe = pipe
            best_lgbm_cfg = {**cfg, "best_iteration": res["best_iteration"]}
            best_lgbm_tau = tau
            best_lgbm_stats = cost_stats

    training_timings["lightgbm_champion"] = round(time.perf_counter() - t_lgb_start, 3)
    val_leaderboard["lightgbm_champion"] = {
        "val_pr_auc": best_lgbm_pr_auc,
        "val_roc_auc": float(roc_auc_score(y_val, best_lgbm_pipe.predict_proba(X_val)[:, 1])),
        "threshold": best_lgbm_tau,
        "selected_config": best_lgbm_cfg["name"],
        **best_lgbm_stats,
    }

    # ------------------------------------------------------------------
    # Serialize production artifacts cleanly
    # ------------------------------------------------------------------
    joblib.dump(best_lgbm_pipe, CHAMPION_MODEL_PATH, compress=3)
    joblib.dump(logreg_pipe, BASELINE_MODEL_PATH, compress=3)
    joblib.dump(rf_pipe, ARTIFACTS_DIR / "random_forest.joblib", compress=3)

    champion_sha = compute_file_sha256(CHAMPION_MODEL_PATH)
    monitor_features = ["Amount", "V14", "V17", "V12", "V10", "V4", "V11", "V3", "V7"]
    drift_reference = _compute_reference_drift_stats(train_df, monitor_features)

    # Store feature importances (gain) from champion LightGBM
    clf = best_lgbm_pipe.named_steps["classifier"]
    gain_importances = clf.booster_.feature_importance(importance_type="gain")
    total_gain = float(np.sum(gain_importances)) or 1.0
    feature_importance_list = sorted(
        [
            {"feature": feat, "gain": float(g), "gain_pct": float(g / total_gain * 100.0)}
            for feat, g in zip(ENGINEERED_FEATURES, gain_importances)
        ],
        key=lambda x: x["gain"],
        reverse=True,
    )

    metadata = {
        "model_version": "fraud-lgbm-v1.0.0",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_file": CHAMPION_MODEL_PATH.name,
        "artifact_sha256": champion_sha,
        "artifact_size_kb": round(CHAMPION_MODEL_PATH.stat().st_size / 1024.0, 2),
        "raw_features": RAW_FEATURES,
        "engineered_features": ENGINEERED_FEATURES,
        "decision_threshold": best_lgbm_tau,
        "baseline_thresholds": {
            "heuristic_rule": heur_tau,
            "logistic_regression": logreg_tau,
            "random_forest": rf_tau,
            "lightgbm_champion": best_lgbm_tau,
        },
        "cost_matrix": {
            "cost_false_negative_usd": COST_FALSE_NEGATIVE,
            "cost_false_positive_usd": COST_FALSE_POSITIVE,
        },
        "champion_hyperparameters": best_lgbm_cfg,
        "lgbm_tuning_results": lgbm_tuning_results,
        "training_timings_sec": training_timings,
        "validation_leaderboard": val_leaderboard,
        "leakage_audit": audit.to_dict(),
        "feature_bounds": {
            "amount_p99": float(np.quantile(train_df["Amount"], 0.99)),
            "amount_p999": float(np.quantile(train_df["Amount"], 0.999)),
            "amount_max_train": float(train_df["Amount"].max()),
        },
        "drift_reference": drift_reference,
        "top_feature_importances": feature_importance_list[:15],
    }

    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info(
        "Exported champion model (%s, %.1f KB) and metadata to %s",
        CHAMPION_MODEL_PATH.name,
        metadata["artifact_size_kb"],
        ARTIFACTS_DIR,
    )
    return metadata


if __name__ == "__main__":
    train_and_export()
