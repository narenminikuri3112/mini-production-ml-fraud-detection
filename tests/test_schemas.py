"""Unit tests for Pydantic v2 request/response payload contracts."""

import math
import pytest
from pydantic import ValidationError

from serving.schemas import BatchPredictionRequest, TransactionPayload


def _valid_payload_dict():
    d = {"transaction_id": "txn-001", "Time": 45200.0, "Amount": 89.50}
    for i in range(1, 29):
        d[f"V{i}"] = 0.1 * i
    return d


def test_valid_transaction_payload():
    p = TransactionPayload(**_valid_payload_dict())
    assert p.Amount == 89.50
    assert p.transaction_id == "txn-001"
    assert len(p.to_feature_dict()) == 30


def test_optional_missing_v_features_allowed():
    d = _valid_payload_dict()
    d["V14"] = None
    del d["V17"]
    p = TransactionPayload(**d)
    assert p.V14 is None
    assert p.V17 is None


def test_rejects_negative_amount():
    d = _valid_payload_dict()
    d["Amount"] = -1.0
    with pytest.raises(ValidationError):
        TransactionPayload(**d)


def test_rejects_nan_and_infinity():
    d = _valid_payload_dict()
    d["V14"] = float("nan")
    with pytest.raises(ValidationError):
        TransactionPayload(**d)

    d["V14"] = float("inf")
    with pytest.raises(ValidationError):
        TransactionPayload(**d)


def test_rejects_extra_undeclared_fields():
    d = _valid_payload_dict()
    d["rogue_field"] = 42
    with pytest.raises(ValidationError):
        TransactionPayload(**d)


def test_batch_rejects_empty_list():
    with pytest.raises(ValidationError):
        BatchPredictionRequest(transactions=[])
