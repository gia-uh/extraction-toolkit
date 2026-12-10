from __future__ import annotations

from pathlib import Path

import pytest

from extraction_toolkit import Extractor, schema

pytestmark = pytest.mark.integration

ROOT = Path.home() / ".local/share/extraction-toolkit/models"


@pytest.mark.skipif(not (ROOT / "nuner-zero@fp16").is_dir(), reason="NuNER Zero not cached")
def test_nuner_zero_real_smoke():
    result = Extractor("nuner-zero", variant="fp16").extract(
        "Alice works at Acme in London.",
        schema(
            entities={
                "person": "names of people",
                "organization": "companies",
                "location": "cities",
            }
        ),
    )
    assert any(entity.label == "person" for entity in result.entities)
    assert any(entity.label == "organization" for entity in result.entities)


@pytest.mark.skipif(
    not (ROOT / "gliner2.1-multi@fp16").is_dir(),
    reason="GLiNER 2.1 not cached",
)
def test_gliner21_real_smoke():
    result = Extractor("gliner2.1-multi", variant="fp16").extract(
        "Alice works at Acme in London.",
        schema(entities={"person": "names", "location": "cities"}),
    )
    assert any(entity.label == "person" for entity in result.entities)
