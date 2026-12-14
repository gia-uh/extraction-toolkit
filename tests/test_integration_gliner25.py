from __future__ import annotations

from pathlib import Path

import pytest

from extraction_toolkit import Extractor, field, record, relation, schema

pytestmark = pytest.mark.integration

MODEL = Path.home() / ".local/share/extraction-toolkit/models/gliner2.5-multi@int8"
MODEL_FP32 = Path.home() / ".local/share/extraction-toolkit/models/gliner2.5-multi@fp32"


@pytest.mark.skipif(not MODEL.is_dir(), reason="GLiNER 2.5 int8 is not in the local cache")
def test_gliner25_real_smoke():
    extractor = Extractor("gliner2.5-multi", variant="int8")
    result = extractor.extract(
        "Alice works at Acme in London.",
        schema(
            entities={
                "person": "names of people",
                "organization": "companies",
                "location": "cities",
            },
            relations={"works_for": relation("person", "organization")},
            records={
                "contact": record(
                    fields={
                        "name": field("string", "person name"),
                        "company": field("string", "company name"),
                    },
                    anchor="name",
                )
            },
        ),
    )
    assert any(entity.label == "person" for entity in result.entities)
    assert any(entity.label == "organization" for entity in result.entities)
    assert result.records
    assert result.records[0].fields["name"]


@pytest.mark.skipif(not MODEL_FP32.is_dir(), reason="GLiNER 2.5 fp32 is not in the local cache")
def test_gliner25_multi_record_field_association():
    result = Extractor("gliner2.5-multi", variant="fp32").extract(
        "Bob works at Globex; email bob@globex.com. "
        "Carol works at Initech; email carol@initech.com.",
        schema(
            records={
                "contact": record(
                    fields={
                        "name": field("string", "full name", required=True),
                        "company": field("string", "company"),
                        "email": field("string", "email address"),
                    },
                    anchor="name",
                    cardinality="many",
                )
            }
        ),
    )
    contacts = {item.fields["name"]: item.fields for item in result.records}
    assert contacts["Bob"] == {
        "name": "Bob",
        "company": "Globex",
        "email": "bob@globex.com",
    }
    assert contacts["Carol"] == {
        "name": "Carol",
        "company": "Initech",
        "email": "carol@initech.com",
    }
