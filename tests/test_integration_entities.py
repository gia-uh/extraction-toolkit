from __future__ import annotations

from pathlib import Path

import pytest

from extraction_toolkit import Extractor, schema

pytestmark = pytest.mark.integration

ROOT = Path.home() / ".local/share/extraction-toolkit/models"


@pytest.mark.skipif(
    not (ROOT / "gliner-biomed-small@fp32").is_dir(),
    reason="GLiNER-BioMed is not cached",
)
def test_biomed_real_smoke():
    result = Extractor("gliner-biomed-small").extract(
        "Patient has diabetes and takes metformin.",
        schema(entities={"disease": "diseases", "drug": "drugs"}),
    )
    assert any(entity.label == "disease" for entity in result.entities)
    assert any(entity.label == "drug" for entity in result.entities)


@pytest.mark.skipif(
    not (ROOT / "gliner-pii-multi@fp16").is_dir(),
    reason="GLiNER PII is not cached",
)
def test_pii_real_smoke():
    result = Extractor("gliner-pii-multi").extract(
        "Contact john@acme.com or +1 555 0100.",
        schema(entities={"email": "email addresses", "phone": "phone numbers"}),
    )
    assert any(entity.label == "email" for entity in result.entities)
    assert any(entity.label == "phone" for entity in result.entities)
