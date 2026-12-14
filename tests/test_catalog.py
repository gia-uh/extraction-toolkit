from __future__ import annotations

import pytest

from extraction_toolkit import catalog
from extraction_toolkit.catalog import (
    Capabilities,
    CatalogModel,
    GraphSpec,
    Variant,
    parse_alias,
    select_variant,
)
from extraction_toolkit.errors import ModelNotFoundError, VariantNotFoundError


def _variant(name: str = "fp16", role: str = "default") -> Variant:
    return Variant(
        name=name,
        repo="org/model",
        graphs=(
            GraphSpec("encoder", "encoder.onnx", sha256="a" * 64),
            GraphSpec("tokenizer", "tokenizer.json", sha256="b" * 64),
        ),
        quant="fp16",
        size_mb=10.0,
        role=role,  # type: ignore[arg-type]
    )


def test_variant_files_and_hashes():
    variant = _variant()
    assert variant.files == {"encoder": "encoder.onnx", "tokenizer": "tokenizer.json"}
    assert variant.sha256 == {"encoder": "a" * 64, "tokenizer": "b" * 64}


def test_catalog_model_info_and_default_variant():
    model = CatalogModel(
        id="demo",
        name="Demo",
        contract="fake",
        license="MIT",
        params="1M",
        architecture="tiny",
        variants=(_variant("fp32", "quality"), _variant("fp16")),
        capabilities=Capabilities(tasks=("entities",)),
    )
    assert model.default_variant is not None
    assert model.default_variant.name == "fp16"
    assert model.info.to_dict()["default_variant"] == "fp16"
    assert select_variant(model, "fp32").name == "fp32"
    with pytest.raises(VariantNotFoundError):
        select_variant(model, "int8")


def test_capabilities_require_record_mode():
    with pytest.raises(ValueError):
        Capabilities(tasks=frozenset({"entities", "records"}))


def test_variant_capabilities_override_model_defaults():
    variant = Variant(
        name="head",
        repo="org/model",
        graphs=(GraphSpec("encoder", "encoder.onnx"),),
        quant="fp16",
        size_mb=1.0,
        capabilities=Capabilities(
            tasks=frozenset({"entities", "records"}),
            record_modes=frozenset({"head"}),
        ),
    )
    model = CatalogModel(
        id="demo",
        name="Demo",
        contract="fake",
        license="MIT",
        params="",
        architecture="",
        capabilities=Capabilities(tasks=frozenset({"entities"})),
        variants=(variant,),
    )
    assert model.capabilities_for(variant).record_modes == frozenset({"head"})
    assert model.capabilities_for(None) == model.capabilities
    assert model.contract_for(variant) == "fake"


def test_q4f16_variants_are_defaults():
    for identifier, expected_f1 in (
        ("gliner2.1-multi", 0.8571428571428572),
        ("nuner-zero", 1.0),
        ("nuner-zero-span", 1.0),
        ("gliner-pii-multi", 0.9259259259259259),
    ):
        model = catalog.get(identifier)
        assert model is not None
        variant = select_variant(model, "q4f16")
        assert variant is model.default_variant
        assert variant.role == "default"
        assert variant.quant == "q4f16"
        assert variant.parity is not None
        assert variant.parity["f1"] == pytest.approx(expected_f1)
        assert select_variant(model, "fp16").role == "quality"


def test_pii_q8emb4_is_a_measured_edge_variant():
    model = catalog.get("gliner-pii-multi")
    assert model is not None
    variant = select_variant(model, "q8emb4")
    assert variant.role == "edge"
    assert variant.size_mb < select_variant(model, "q4f16").size_mb
    assert variant.parity is not None
    assert variant.parity["f1"] == variant.parity["reference_f1"]


def test_every_catalog_model_has_one_default_and_measured_parity():
    for model in catalog.CATALOG:
        defaults = [variant for variant in model.variants if variant.role == "default"]
        assert len(defaults) == 1, model.id
        for variant in model.variants:
            if variant.parity and "f1" in variant.parity:
                reference = variant.parity.get("reference_f1", variant.parity["f1"])
                assert variant.parity["f1"] >= reference - 0.01, (model.id, variant.name)


def test_variants_carry_an_explicit_license():
    for model in catalog.CATALOG:
        for variant in model.variants:
            assert variant.license, (model.id, variant.name)
            assert variant.to_dict()["license"] == variant.license
        info = model.info.to_dict()
        assert all(item["license"] for item in info["variants"])
    pii = catalog.get("gliner-pii-multi")
    assert pii is not None
    assert "community conversion" in select_variant(pii, "q8emb4").license
    xlarge = catalog.get("gliner-x-large")
    assert xlarge is not None
    assert "non-commercial" in select_variant(xlarge, "fp32").license.lower()


def test_license_flags_are_explicit():
    assert "non-commercial" in (catalog.get("gliner-x-large").license or "").lower()
    assert "not declared" in (catalog.get("gliner-pii-multi").license or "").lower()
    assert "local export" in (catalog.get("gliner2.5-multi").license or "").lower()


def test_catalog_has_runnable_models():
    assert {model.id for model in catalog.CATALOG} == {
        "gliner2.5-multi",
        "gliner2.1-multi",
        "nuner-zero",
        "nuner-zero-span",
        "gliner-biomed-small",
        "gliner-pii-multi",
        "gliner2-base",
        "gliner-x-large",
        "gliner-relex-large",
    }
    assert all(model.default_variant is not None for model in catalog.CATALOG)


def test_local_variant_cannot_be_downloaded(home):
    from extraction_toolkit.models import ModelStore

    with pytest.raises(ModelNotFoundError, match="local variant"):
        ModelStore(home=home).download("gliner2.5-multi", "fp32")


def test_parse_alias(monkeypatch):
    model = CatalogModel(
        id="demo",
        name="Demo",
        contract="fake",
        license="MIT",
        params="",
        architecture="",
        variants=(_variant("fp16"),),
    )
    monkeypatch.setitem(catalog.CATALOG_BY_ID, "demo", model)
    assert parse_alias("demo@fp16") == ("demo", "fp16")
    assert parse_alias("demo@int8") == ("demo", "int8")
    assert parse_alias("other") == ("other", None)
    with pytest.raises(VariantNotFoundError, match="available"):
        select_variant(model, "int8")
