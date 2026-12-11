from __future__ import annotations

from pathlib import Path

import pytest

from extraction_toolkit.errors import ModelNotFoundError, VariantNotFoundError
from extraction_toolkit.models import ModelStore


def _source(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    source.mkdir()
    (source / "encoder.onnx").write_bytes(b"not-a-real-onnx")
    (source / "tokenizer.json").write_text("{}", encoding="utf-8")
    return source


def test_store_import_and_resolve(home, tmp_path):
    store = ModelStore(home=home)
    entry = store.import_model(
        _source(tmp_path),
        name="demo",
        adapter="fake",
        files={"encoder": "encoder.onnx", "tokenizer": "tokenizer.json"},
    )
    assert entry.identifier == "demo"
    assert entry.variant == "local"
    assert store.get("demo") is not None
    resolved = store.resolve("demo")
    assert resolved.path is not None
    assert resolved.files["encoder"] == "encoder.onnx"


def test_store_import_with_custom_variant(home, tmp_path):
    store = ModelStore(home=home)
    entry = store.import_model(
        _source(tmp_path),
        name="gliner2.1-multi",
        variant="q4local",
        adapter="fake",
    )
    assert entry.variant == "q4local"
    assert store.get("gliner2.1-multi", "q4local") is not None
    store.use("gliner2.1-multi", "q4local")
    assert store.current() == "gliner2.1-multi"
    assert store.current_variant() == "q4local"


def test_catalog_alias_resolves_without_cache(home):
    store = ModelStore(home=home)
    resolved = store.resolve("gliner2.1-multi@q4f16")
    assert resolved.identifier == "gliner2.1-multi"
    assert resolved.origin == "catalog"
    assert resolved.path is None
    assert resolved.variant is not None
    assert resolved.variant.name == "q4f16"


def test_unknown_catalog_alias_lists_variants(home):
    store = ModelStore(home=home)
    with pytest.raises(VariantNotFoundError, match="q4f16"):
        store.resolve("gliner2.1-multi@missing")


def test_store_use_accepts_cached_alias(home, tmp_path):
    store = ModelStore(home=home)
    store.import_model(
        _source(tmp_path),
        name="gliner2.1-multi",
        variant="q4f16",
        adapter="fake",
    )
    store.use("gliner2.1-multi@q4f16")
    assert store.current() == "gliner2.1-multi"
    assert store.current_variant() == "q4f16"


def test_store_use_and_delete(home, tmp_path):
    store = ModelStore(home=home)
    store.import_model(_source(tmp_path), name="demo", adapter="fake")
    store.use("demo")
    assert store.current() == "demo"
    with pytest.raises(ModelNotFoundError):
        store.delete("demo")


def test_unknown_model_raises(home):
    store = ModelStore(home=home)
    with pytest.raises(ModelNotFoundError):
        store.resolve("missing-model")
