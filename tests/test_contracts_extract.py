from __future__ import annotations

import pytest
from pydantic import ValidationError

from extraction_toolkit import schema
from extraction_toolkit.contracts import (
    ExtractRequest,
    ExtractSchemaModel,
    extraction_response,
    request_schema,
    response_from_extraction,
)


def test_request_to_domain(fake_extractor):
    request = ExtractRequest.model_validate(
        {
            "model": "fake",
            "text": "Ada works at Acme.",
            "schema": {"entities": {"person": "names"}},
        }
    )
    domain = request_schema(request)
    assert domain.entities is not None
    assert domain.entities.labels == {"person": "names"}

    result = fake_extractor.extract(request.text, domain)
    response = response_from_extraction(result)
    assert response.entities[0].label == "person"
    assert response.usage.input_tokens > 0


def test_empty_schema_is_rejected():
    with pytest.raises(ValidationError):
        ExtractSchemaModel.model_validate({})


def test_batch_response_projection(fake_extractor):
    result = fake_extractor.extract("Ada", schema(entities={"person": "names"}))
    response = extraction_response(result)
    assert response.model == "(none)"


def test_record_schema_wire_roundtrip():
    model = ExtractSchemaModel.model_validate(
        {
            "records": {
                "contact": {
                    "fields": {"name": {"type": "string", "description": "full name"}},
                    "anchor": "name",
                }
            }
        }
    )
    assert model.to_domain().records is not None


def test_nested_record_wire_roundtrip():
    model = ExtractSchemaModel.model_validate(
        {
            "records": {
                "company": {
                    "fields": {
                        "name": {"type": "string", "description": "company name"},
                        "employees": {
                            "type": "list",
                            "description": "employees",
                            "items": {
                                "type": "record",
                                "description": "employee",
                                "record": {
                                    "fields": {
                                        "name": {
                                            "type": "string",
                                            "description": "employee name",
                                        }
                                    }
                                },
                            },
                        },
                    }
                }
            }
        }
    )
    domain = model.to_domain()
    assert domain.records is not None
    field = domain.records.records["company"].fields["employees"]
    assert field.items is not None
    assert field.items.record is not None


def test_attributes_wire_roundtrip():
    model = ExtractSchemaModel.model_validate(
        {
            "entities": {"person": "names"},
            "attributes": {
                "sentiment": {
                    "label": "sentiment",
                    "choices": ["positive", "negative"],
                    "applies_to": ["person"],
                }
            },
        }
    )
    domain = model.to_domain()
    assert domain.attributes is not None
    assert domain.attributes.attributes["sentiment"].choices == ("positive", "negative")
    assert "attributes" in domain.to_dict()
