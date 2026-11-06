from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from extraction_toolkit import Extractor
from extraction_toolkit.adapters.fake import FakeAdapter
from extraction_toolkit.server import create_app

pytestmark = pytest.mark.fuzz

CASES = [
    {},
    {"text": ""},
    {"text": "x", "schema": {}},
    {"text": "x", "schema": {"records": {}}},
    {"text": "x", "schema": {"entities": {"person": "names"}}, "threshold": 3},
]


@pytest.mark.parametrize("body", CASES)
def test_malformed_bodies_fail_cleanly(body):
    client = TestClient(create_app(model=Extractor(adapter=FakeAdapter())))
    response = client.post("/v1/extract", json=body)
    assert response.status_code in {400, 422}
    assert "error" in response.json() or "detail" in response.json()
