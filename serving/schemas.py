"""Pydantic v2 request/response contracts with strict payload validation."""

from __future__ import annotations

import math
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _reject_non_finite(value: Optional[float], field_name: str) -> Optional[float]:
    if value is None:
        return None
    if math.isnan(value) or math.isinf(value):
        raise ValueError(f"Field '{field_name}' must be a finite number (got {value}).")
    return float(value)


class TransactionPayload(BaseModel):
    """Input contract for a single payment transaction scoring request.

    - `Time` and `Amount` are required non-negative finite floats.
    - `V1`..`V28` are optional finite floats so partial/degraded upstream feature feeds
      can still be scored safely using training-set median imputation inside the pipeline.
    - Extra unknown fields are forbidden to prevent silent schema drift.
    """

    model_config = ConfigDict(extra="forbid")

    transaction_id: Optional[str] = Field(
        default=None,
        max_length=128,
        description="Optional idempotency / correlation ID propagated to response logs.",
    )
    Time: float = Field(..., ge=0.0, description="Seconds elapsed since reference epoch (>= 0).")
    Amount: float = Field(..., ge=0.0, le=1e9, description="Transaction amount in USD (>= 0).")

    V1: Optional[float] = None
    V2: Optional[float] = None
    V3: Optional[float] = None
    V4: Optional[float] = None
    V5: Optional[float] = None
    V6: Optional[float] = None
    V7: Optional[float] = None
    V8: Optional[float] = None
    V9: Optional[float] = None
    V10: Optional[float] = None
    V11: Optional[float] = None
    V12: Optional[float] = None
    V13: Optional[float] = None
    V14: Optional[float] = None
    V15: Optional[float] = None
    V16: Optional[float] = None
    V17: Optional[float] = None
    V18: Optional[float] = None
    V19: Optional[float] = None
    V20: Optional[float] = None
    V21: Optional[float] = None
    V22: Optional[float] = None
    V23: Optional[float] = None
    V24: Optional[float] = None
    V25: Optional[float] = None
    V26: Optional[float] = None
    V27: Optional[float] = None
    V28: Optional[float] = None

    @field_validator("*", mode="after")
    @classmethod
    def check_finite_floats(cls, v, info):
        if isinstance(v, float):
            return _reject_non_finite(v, info.field_name)
        return v

    def to_feature_dict(self) -> Dict[str, Optional[float]]:
        """Extract raw model feature dictionary excluding request metadata."""
        data = self.model_dump(exclude={"transaction_id"})
        return data


class BatchPredictionRequest(BaseModel):
    """Input contract for micro-batch scoring (1 to 1,000 transactions per request)."""

    model_config = ConfigDict(extra="forbid")

    transactions: List[TransactionPayload] = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Non-empty list of transaction payloads to score.",
    )


class PredictionResponse(BaseModel):
    """Output contract for a single scored transaction."""

    transaction_id: Optional[str]
    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    is_fraud: bool
    risk_tier: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    decision_threshold: float
    scoring_mode: Literal["primary_ml", "heuristic_fallback"]
    model_version: str
    warnings: List[str] = Field(default_factory=list)
    latency_ms: float = Field(..., ge=0.0)


class BatchPredictionResponse(BaseModel):
    """Output contract for micro-batch scoring."""

    count: int
    flagged_count: int
    scoring_mode: Literal["primary_ml", "heuristic_fallback"]
    model_version: str
    total_latency_ms: float
    predictions: List[PredictionResponse]


class HealthResponse(BaseModel):
    """Service liveness and model readiness telemetry."""

    status: Literal["healthy", "degraded"]
    model_loaded: bool
    operating_mode: Literal["primary_ml", "heuristic_fallback"]
    model_version: str
    artifact_sha256: Optional[str]
    decision_threshold: float
    uptime_seconds: float


class ServiceMetricsResponse(BaseModel):
    """In-process runtime telemetry snapshot."""

    total_requests: int
    total_transactions_scored: int
    flagged_fraud_count: int
    fallback_invocations: int
    validation_errors: int
    internal_errors: int
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
