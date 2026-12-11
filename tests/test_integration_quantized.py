from __future__ import annotations

from pathlib import Path

import pytest

from extraction_toolkit import Extractor, schema

pytestmark = pytest.mark.integration

ROOT = Path.home() / ".local/share/extraction-toolkit/models"


@pytest.mark.skipif(
    not (ROOT / "gliner2.1-multi@q4f16").is_dir(),
    reason="GLiNER 2.1 q4f16 is not cached",
)
def test_gliner21_q4f16_real_smoke():
    result = Extractor("gliner2.1-multi", variant="q4f16").extract(
        "Steve Jobs founded Apple Inc. in Cupertino on April 1, 1976.",
        schema(
            entities={
                "person": "people",
                "company": "companies",
                "city": "cities",
                "date": "dates",
            }
        ),
    )
    got = {(entity.text, entity.label) for entity in result.entities}
    assert {("Steve Jobs", "person"), ("Apple Inc.", "company"), ("Cupertino", "city")} <= got


@pytest.mark.skipif(
    not (ROOT / "gliner-pii-multi@q4f16").is_dir(),
    reason="GLiNER PII q4f16 is not cached",
)
def test_pii_q4f16_real_smoke():
    result = Extractor("gliner-pii-multi", variant="q4f16").extract(
        "Contact john@acme.com or +1 555 0100.",
        schema(entities={"email": "email addresses", "phone": "phone numbers"}),
    )
    got = {(entity.text, entity.label) for entity in result.entities}
    assert {("john@acme.com", "email"), ("+1 555 0100", "phone")} <= got


@pytest.mark.skipif(
    not (ROOT / "gliner-pii-multi@q8emb4").is_dir(),
    reason="GLiNER PII q8emb4 is not cached",
)
def test_pii_q8emb4_real_smoke():
    result = Extractor("gliner-pii-multi", variant="q8emb4").extract(
        "Contact john@acme.com or +1 555 0100.",
        schema(entities={"email": "email addresses", "phone": "phone numbers"}),
    )
    got = {(entity.text, entity.label) for entity in result.entities}
    assert {("john@acme.com", "email"), ("+1 555 0100", "phone")} <= got


@pytest.mark.skipif(
    not (ROOT / "nuner-zero@q4f16").is_dir(),
    reason="NuNER Zero q4f16 is not cached",
)
def test_nuner_zero_q4f16_real_smoke():
    result = Extractor("nuner-zero", variant="q4f16").extract(
        "Alice works at Acme in London.",
        schema(
            entities={
                "person": "names of people",
                "organization": "companies",
                "location": "cities",
            }
        ),
    )
    got = {(entity.text, entity.label) for entity in result.entities}
    assert {("Alice", "person"), ("Acme", "organization"), ("London", "location")} <= got


@pytest.mark.skipif(
    not (ROOT / "nuner-zero-span@q4f16").is_dir(),
    reason="NuNER Zero span q4f16 is not cached",
)
def test_nuner_zero_span_q4f16_real_smoke():
    result = Extractor("nuner-zero-span", variant="q4f16").extract(
        "Alice works at Acme in London.",
        schema(
            entities={
                "person": "names of people",
                "organization": "companies",
                "location": "cities",
            }
        ),
    )
    got = {(entity.text, entity.label) for entity in result.entities}
    assert {("Alice", "person"), ("Acme", "organization"), ("London", "location")} <= got
