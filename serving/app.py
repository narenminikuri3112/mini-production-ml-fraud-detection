"""Production FastAPI inference service for real-time fraud detection.

Features:
- Decoupled artifact loading via FastAPI lifespan (zero per-request disk I/O).
- Strict Pydantic v2 payload validation with structured HTTP 422 error responses.
- Low-latency single-thread LightGBM inference + vectorized micro-batch endpoint.
- Automatic graceful degradation to deterministic HeuristicFraudScorer on model error.
- Rolling latency percentiles (p50/p95/p99) and operational counters via /metrics.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Deque, Dict, List, Literal, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Header, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from serving.fallback import HeuristicFraudScorer
from serving.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    PredictionResponse,
    ServiceMetricsResponse,
    TransactionPayload,
)
from src.config import CHAMPION_MODEL_PATH, METADATA_PATH, RAW_FEATURES, V_FEATURES
from src.data_pipeline import compute_file_sha256

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("fraud_serving")


def classify_risk_tier(prob: float, threshold: float) -> Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]:
    """Map fraud probability to operational action tiers."""
    if prob >= max(0.85, threshold * 1.4):
        return "CRITICAL"
    if prob >= threshold:
        return "HIGH"
    if prob >= threshold * 0.40:
        return "MEDIUM"
    return "LOW"


class FraudModelService:
    """Encapsulates model artifact lifecycle, scoring, fallback, and telemetry."""

    def __init__(
        self,
        model_path: Path = CHAMPION_MODEL_PATH,
        metadata_path: Path = METADATA_PATH,
    ) -> None:
        self.model_path = model_path
        self.metadata_path = metadata_path
        self.pipeline = None
        self.metadata: Dict = {}
        self.artifact_sha256: Optional[str] = None
        self.model_loaded: bool = False
        self.model_version: str = "unloaded"
        self.decision_threshold: float = HeuristicFraudScorer.DEFAULT_THRESHOLD
        self.amount_p999: float = 5000.0
        self.fallback = HeuristicFraudScorer()
        self.started_at = time.monotonic()

        # Operational telemetry counters (rolling window of last 5,000 latencies)
        self.total_requests: int = 0
        self.total_transactions_scored: int = 0
        self.flagged_fraud_count: int = 0
        self.fallback_invocations: int = 0
        self.validation_errors: int = 0
        self.internal_errors: int = 0
        self._latencies_ms: Deque[float] = deque(maxlen=5000)

    def load(self) -> None:
        """Load serialized pipeline and metadata from disk; degrade cleanly on error."""
        try:
            if not self.model_path.exists():
                raise FileNotFoundError(f"Model artifact not found at {self.model_path}")
            self.pipeline = joblib.load(self.model_path)
            self.artifact_sha256 = compute_file_sha256(self.model_path)

            # Enforce single-threaded scoring for predictable low p99 latency on online API calls
            classifier = getattr(self.pipeline, "named_steps", {}).get("classifier")
            if classifier is not None and hasattr(classifier, "set_params"):
                try:
                    classifier.set_params(n_jobs=1)
                except Exception:
                    pass

            if self.metadata_path.exists():
                self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
                self.model_version = str(self.metadata.get("model_version", "lgbm-v1"))
                self.decision_threshold = float(self.metadata.get("decision_threshold", 0.5))
                self.amount_p999 = float(
                    self.metadata.get("feature_bounds", {}).get("amount_p999", 5000.0)
                )
            else:
                self.model_version = "lgbm-v1-no-meta"

            # Warm up pipeline on one dummy zero vector to eliminate cold-start JIT/allocation spike
            warmup_row = {col: 0.0 for col in RAW_FEATURES}
            _ = self.pipeline.predict_proba(pd.DataFrame([warmup_row], columns=RAW_FEATURES))

            self.model_loaded = True
            logger.info(
                "Loaded model artifact %s | version=%s | threshold=%.4f | sha256=%s",
                self.model_path.name,
                self.model_version,
                self.decision_threshold,
                self.artifact_sha256[:12],
            )
        except Exception as exc:
            self.pipeline = None
            self.model_loaded = False
            self.model_version = "fallback-heuristic-v1"
            self.decision_threshold = HeuristicFraudScorer.DEFAULT_THRESHOLD
            logger.error(
                "Failed to load primary ML artifact (%s). Operating in DEGRADED heuristic fallback mode.",
                exc,
            )

    def _inspect_input_warnings(self, feature_dict: Dict[str, Optional[float]]) -> List[str]:
        """Emit non-fatal data-quality warnings for missing features or extreme outliers."""
        warnings: List[str] = []
        missing_v = sum(1 for col in V_FEATURES if feature_dict.get(col) is None)
        if missing_v > 0:
            warnings.append(f"missing_features_imputed:{missing_v}")

        amt = feature_dict.get("Amount")
        if amt is not None and amt > self.amount_p999:
            warnings.append(f"extreme_amount_outlier:>{self.amount_p999:.0f}")

        max_abs_v = 0.0
        for col in V_FEATURES:
            val = feature_dict.get(col)
            if val is not None and abs(val) > max_abs_v:
                max_abs_v = abs(val)
        if max_abs_v > 25.0:
            warnings.append(f"extreme_pca_outlier:max_abs={max_abs_v:.1f}")

        return warnings

    def score_records(
        self,
        payloads: List[TransactionPayload],
        force_fallback: bool = False,
    ) -> Tuple[List[PredictionResponse], Literal["primary_ml", "heuristic_fallback"], float]:
        """Score one or more validated transaction payloads with automatic fallback."""
        t0 = time.perf_counter()
        feature_dicts = [p.to_feature_dict() for p in payloads]
        warnings_list = [self._inspect_input_warnings(d) for d in feature_dicts]

        scoring_mode: Literal["primary_ml", "heuristic_fallback"] = "primary_ml"
        threshold = self.decision_threshold
        version = self.model_version

        try:
            if force_fallback:
                raise RuntimeError("Simulated primary model fault via X-Simulate-Model-Failure header")
            if not self.model_loaded or self.pipeline is None:
                raise RuntimeError("Primary ML pipeline is not loaded")

            df = pd.DataFrame(feature_dicts, columns=RAW_FEATURES)
            probs = self.pipeline.predict_proba(df)[:, 1].astype(float).tolist()
            # Guard against NaN/Inf from corrupted runtime state
            if any(math.isnan(p) or math.isinf(p) for p in probs):
                raise ValueError("Model emitted non-finite probability")
        except Exception as exc:
            scoring_mode = "heuristic_fallback"
            threshold = HeuristicFraudScorer.DEFAULT_THRESHOLD
            version = f"{self.model_version}:fallback"
            self.fallback_invocations += 1
            if not force_fallback:
                self.internal_errors += 1
            logger.warning("Scoring degraded to heuristic fallback: %s", exc)
            probs = self.fallback.score_batch(feature_dicts)
            for w in warnings_list:
                w.append("degraded_scoring_fallback_active")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = elapsed_ms / max(len(payloads), 1)

        responses: List[PredictionResponse] = []
        flagged = 0
        for payload, prob, warns in zip(payloads, probs, warnings_list):
            prob_clamped = max(0.0, min(1.0, float(prob)))
            is_fraud = prob_clamped >= threshold
            if is_fraud:
                flagged += 1
            responses.append(
                PredictionResponse(
                    transaction_id=payload.transaction_id,
                    fraud_probability=round(prob_clamped, 6),
                    is_fraud=is_fraud,
                    risk_tier=classify_risk_tier(prob_clamped, threshold),
                    decision_threshold=round(threshold, 6),
                    scoring_mode=scoring_mode,
                    model_version=version,
                    warnings=warns,
                    latency_ms=round(per_item_ms, 3),
                )
            )

        self.total_requests += 1
        self.total_transactions_scored += len(payloads)
        self.flagged_fraud_count += flagged
        self._latencies_ms.append(elapsed_ms)

        return responses, scoring_mode, elapsed_ms

    def get_health(self) -> HealthResponse:
        return HealthResponse(
            status="healthy" if self.model_loaded else "degraded",
            model_loaded=self.model_loaded,
            operating_mode="primary_ml" if self.model_loaded else "heuristic_fallback",
            model_version=self.model_version,
            artifact_sha256=self.artifact_sha256,
            decision_threshold=round(self.decision_threshold, 6),
            uptime_seconds=round(time.monotonic() - self.started_at, 2),
        )

    def get_metrics(self) -> ServiceMetricsResponse:
        lat_arr = np.array(self._latencies_ms, dtype=float) if self._latencies_ms else np.array([0.0])
        return ServiceMetricsResponse(
            total_requests=self.total_requests,
            total_transactions_scored=self.total_transactions_scored,
            flagged_fraud_count=self.flagged_fraud_count,
            fallback_invocations=self.fallback_invocations,
            validation_errors=self.validation_errors,
            internal_errors=self.internal_errors,
            latency_p50_ms=round(float(np.percentile(lat_arr, 50)), 3),
            latency_p95_ms=round(float(np.percentile(lat_arr, 95)), 3),
            latency_p99_ms=round(float(np.percentile(lat_arr, 99)), 3),
        )


def create_app(
    model_path: Path = CHAMPION_MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
) -> FastAPI:
    """Application factory enabling clean unit testing with custom artifact paths."""
    service = FraudModelService(model_path=model_path, metadata_path=metadata_path)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        service.load()
        yield

    application = FastAPI(
        title="Real-Time Financial Fraud Detection API",
        description="Production ML inference service with leak-free pipeline, Pydantic validation, and heuristic fallback.",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.state.service = service

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        service.validation_errors += 1
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "error": "schema_validation_failed",
                "message": "Input payload violated transaction schema constraints.",
                "details": exc.errors(),
            },
        )

    @application.get("/health", response_model=HealthResponse, tags=["Operations"])
    async def health() -> HealthResponse:
        return service.get_health()

    @application.get("/metrics", response_model=ServiceMetricsResponse, tags=["Operations"])
    async def metrics() -> ServiceMetricsResponse:
        return service.get_metrics()

    @application.post("/predict", response_model=PredictionResponse, tags=["Inference"])
    async def predict(
        payload: TransactionPayload,
        x_simulate_model_failure: Optional[str] = Header(default=None),
    ) -> PredictionResponse:
        force_fallback = (x_simulate_model_failure or "").lower() == "true"
        preds, _, _ = service.score_records([payload], force_fallback=force_fallback)
        return preds[0]

    @application.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
    async def predict_batch(
        request_body: BatchPredictionRequest,
        x_simulate_model_failure: Optional[str] = Header(default=None),
    ) -> BatchPredictionResponse:
        force_fallback = (x_simulate_model_failure or "").lower() == "true"
        preds, mode, elapsed_ms = service.score_records(
            request_body.transactions, force_fallback=force_fallback
        )
        flagged = sum(1 for p in preds if p.is_fraud)
        return BatchPredictionResponse(
            count=len(preds),
            flagged_count=flagged,
            scoring_mode=mode,
            model_version=preds[0].model_version if preds else service.model_version,
            total_latency_ms=round(elapsed_ms, 3),
            predictions=preds,
        )

    return application


app = create_app()
