from __future__ import annotations

from pathlib import Path

import pytest

from extraction_toolkit import Extractor, schema

pytestmark = pytest.mark.integration

MODEL = Path.home() / ".local/share/extraction-toolkit/models/gliner2-base@fp32"


@pytest.mark.skipif(not MODEL.is_dir(), reason="GLiNER2 base is not cached")
def test_gliner2_real_smoke():
    result = Extractor("gliner2-base").extract(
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
    assert any(entity.label == "person" for entity in result.entities)
    assert any(entity.label == "company" for entity in result.entities)
