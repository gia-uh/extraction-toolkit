from __future__ import annotations

from pathlib import Path

import pytest

from extraction_toolkit import Extractor, schema

pytestmark = pytest.mark.integration

MODEL = Path.home() / ".local/share/extraction-toolkit/models/gliner-x-large@fp32"


@pytest.mark.skipif(not MODEL.is_dir(), reason="GLiNER-X large is not cached")
def test_gliner_x_real_smoke():
    result = Extractor("gliner-x-large").extract(
        "Steve Jobs founded Apple Inc. in Cupertino.",
        schema(
            entities={
                "person": "people",
                "company": "companies",
                "city": "cities",
            }
        ),
    )
    assert any(entity.label == "person" for entity in result.entities)
    assert any(entity.label == "company" for entity in result.entities)
