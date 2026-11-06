from __future__ import annotations

import pytest

from extraction_toolkit import (
    ExtractionSchema,
    InvalidSchemaError,
    SchemaRequiredError,
    entities,
    field,
    record,
    records,
    relation,
    schema,
)
from extraction_toolkit.adapters.fake import FakeAdapter
from extraction_toolkit.catalog import Capabilities
from extraction_toolkit.errors import UnsupportedCapabilityError
from extraction_toolkit.extractor import Extractor


def test_entity_schema_and_to_dict():
    entity_schema = entities({"person": "names of people"})
    assert entity_schema.labels == {"person": "names of people"}
    assert entity_schema.to_dict() == {"entities": {"person": "names of people"}}


def test_record_schema_to_dict_and_back():
    source = records(
        {
            "contact": record(
                fields={
                    "name": field("string", "full name", required=True),
                    "kind": field("enum", "kind", choices=("person", "company")),
                },
                cardinality="many",
                anchor="name",
            )
        }
    )
    payload = source.to_dict()
    rebuilt = ExtractionSchema.from_dict(payload)
    assert rebuilt.records is not None
    spec = rebuilt.records.records["contact"]
    assert spec.anchor == "name"
    assert spec.cardinality == "many"
    assert spec.fields["kind"].choices == ("person", "company")


def test_full_schema():
    full = schema(
        entities={"person": "names"},
        relations={"works_for": relation("person", "company")},
        records={"contact": record(fields={"name": field("string", "name")})},
    )
    assert full.tasks == ("entities", "relations", "records")
    assert set(full.to_dict()) == {"entities", "relations", "records"}


def test_empty_schema_is_rejected():
    with pytest.raises(InvalidSchemaError):
        ExtractionSchema()


def test_record_without_fields_is_rejected():
    with pytest.raises(InvalidSchemaError):
        record(fields={})


def test_enum_without_choices_is_rejected():
    with pytest.raises(InvalidSchemaError):
        field("enum", "kind")


def test_anchor_must_be_a_field():
    with pytest.raises(InvalidSchemaError):
        record(fields={"name": field("string", "name")}, anchor="id")


def test_records_require_schema(fake_extractor):
    with pytest.raises(SchemaRequiredError):
        fake_extractor.extract("Ada works at Acme.", None)  # type: ignore[arg-type]


def test_unsupported_task_is_rejected_before_inference():
    adapter = FakeAdapter(
        capabilities=Capabilities(tasks=("entities",), relations=False, records=False)
    )
    extractor = Extractor(adapter=adapter)
    with pytest.raises(UnsupportedCapabilityError):
        extractor.extract(
            "Ada works at Acme.",
            schema(records={"contact": record(fields={"name": field("string", "name")})}),
        )
    assert adapter.calls == []


def test_record_mode_mismatch_is_rejected():
    adapter = FakeAdapter(
        capabilities=Capabilities(
            tasks=("entities", "records"),
            records=True,
            record_mode="fields",
        )
    )
    extractor = Extractor(adapter=adapter)
    with pytest.raises(UnsupportedCapabilityError):
        extractor.extract(
            "Ada works at Acme.",
            schema(records={"contact": record(fields={"name": field("string", "name")})}),
            record_mode="head",
        )
