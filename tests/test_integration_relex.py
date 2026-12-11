from __future__ import annotations

from pathlib import Path

import pytest

from extraction_toolkit import Extractor, relation, schema

pytestmark = pytest.mark.integration

MODEL = Path.home() / ".local/share/extraction-toolkit/models/gliner-relex-large@fp32"


@pytest.mark.skipif(not MODEL.is_dir(), reason="GLiNER-relex large is not cached")
def test_gliner_relex_real_smoke():
    result = Extractor("gliner-relex-large").extract(
        "Alice works at Acme in London.",
        schema(
            entities={
                "person": "names of people",
                "organization": "companies",
                "location": "cities",
            },
            relations={"works_for": relation("person", "organization")},
        ),
    )
    assert any(entity.text == "Alice" and entity.label == "person" for entity in result.entities)
    assert any(rel.head.text == "Alice" and rel.tail.text == "Acme" for rel in result.relations)
