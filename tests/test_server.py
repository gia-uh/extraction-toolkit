from __future__ import annotations

from fastapi.testclient import TestClient

from extraction_toolkit import Extractor
from extraction_toolkit.adapters.fake import FakeAdapter
from extraction_toolkit.catalog import Capabilities
from extraction_toolkit.models import ModelStore
from extraction_toolkit.server import create_app


def _client(model=None, home=None):
    return TestClient(
        create_app(model=model or Extractor(adapter=FakeAdapter()), home=home)
    )


def test_health_and_info():
    client = _client()
    assert client.get("/health").json()["status"] == "ok"
    info = client.get("/v1/info").json()
    assert info["name"] == "extraction-toolkit"
    assert info["contract"] == "extract-v1"


def test_models_expose_variants_and_aliases(tmp_path):
    client = _client(home=str(tmp_path))
    payload = client.get("/v1/models").json()
    model = next(item for item in payload["models"] if item["id"] == "gliner2.1-multi")
    assert model["default_variant"] == "q4f16"
    assert model["cached_variants"] == []
    variant = next(item for item in model["variants"] if item["name"] == "q4f16")
    assert variant["alias"] == "gliner2.1-multi@q4f16"
    assert variant["default"] is True
    assert variant["cached"] is False
    assert payload["current"] is None
    assert payload["current_variant"] is None


def test_models_expose_cached_catalog_variants(tmp_path):
    source = tmp_path / "model"
    source.mkdir()
    (source / "model.onnx").write_bytes(b"x")
    ModelStore(home=tmp_path).import_model(
        source,
        name="gliner2.1-multi",
        variant="q4f16",
        adapter="fake",
        files={"model": "model.onnx"},
    )
    client = _client(home=str(tmp_path))
    payload = client.get("/v1/models").json()
    model = next(item for item in payload["models"] if item["id"] == "gliner2.1-multi")
    assert model["cached_variants"] == ["q4f16"]
    variant = next(item for item in model["variants"] if item["name"] == "q4f16")
    assert variant["cached"] is True
    assert variant["catalog"] is True


def test_info_exposes_current_selection(tmp_path):
    client = _client(home=str(tmp_path))
    info = client.get("/v1/info").json()
    assert "current" in info
    assert "current_variant" in info
    assert "current_alias" in info


def test_catalog_alias_without_cache_is_not_downloaded(tmp_path):
    client = TestClient(create_app(home=str(tmp_path)))
    response = client.post(
        "/v1/extract",
        json={
            "model": "gliner2.1-multi@q4f16",
            "text": "Ada works at Acme.",
            "schema": {"entities": {"person": "names of people"}},
        },
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "model_not_downloaded"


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
