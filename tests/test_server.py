from __future__ import annotations

from fastapi.testclient import TestClient

from extraction_toolkit import Extractor
from extraction_toolkit.adapters.fake import FakeAdapter
from extraction_toolkit.catalog import Capabilities
from extraction_toolkit.server import create_app


def _client(model=None):
    return TestClient(create_app(model=model or Extractor(adapter=FakeAdapter())))


def test_health_and_info():
    client = _client()
    assert client.get("/health").json()["status"] == "ok"
    info = client.get("/v1/info").json()
    assert info["name"] == "extraction-toolkit"
    assert info["contract"] == "extract-v1"


def test_extract_entities():
    client = _client()
    response = client.post(
        "/v1/extract",
        json={
            "text": "Ada works at Acme.",
            "schema": {"entities": {"person": "names of people"}},
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["entities"][0]["label"] == "person"
    assert payload["model"] == "(none)"


def test_unsupported_records_returns_422():
    adapter = FakeAdapter(capabilities=Capabilities(tasks=("entities",)))
    client = _client(Extractor(adapter=adapter))
    response = client.post(
        "/v1/extract",
        json={
            "text": "Ada works at Acme.",
            "schema": {
                "records": {
                    "contact": {
                        "fields": {"name": {"type": "string", "description": "name"}}
                    }
                }
            },
        },
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "unsupported_capability"


def test_malformed_body():
    client = _client()
    response = client.post("/v1/extract", json={"text": "", "schema": {}})
    assert response.status_code == 422
