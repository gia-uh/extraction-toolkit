from __future__ import annotations

from pydantic import BaseModel

from extraction_toolkit import (
    AttributeSpec,
    ExtractionSchema,
    Extractor,
    attributes,
    field,
    record,
    records,
)
from extraction_toolkit.adapters.fake import FakeAdapter

from .test_protocols import EntityOnlyAdapter


def test_nested_records_roundtrip():
    employee = record(
        fields={
            "name": field("string", "employee name", required=True),
            "role": field("string", "role"),
        }
    )
    department = record(
        fields={
            "name": field("string", "department name"),
            "employees": field("list", "employees", items=field("record", "employee", record=employee)),
        }
    )
    company = record(
        fields={
            "name": field("string", "company name", required=True),
            "departments": field("list", "departments", items=field("record", "department", record=department)),
        }
    )
    schema = ExtractionSchema(records=records({"company": company}))
    payload = schema.to_dict()
    rebuilt = ExtractionSchema.from_dict(payload)
    assert rebuilt.records is not None
    departments = rebuilt.records.records["company"].fields["departments"]
    assert departments.type == "list"
    assert departments.items is not None
    assert departments.items.record is not None
    assert departments.items.record.fields["employees"].items is not None


def test_pydantic_import_and_structure():
    class Employee(BaseModel):
        name: str
        role: str

    class Company(BaseModel):
        name: str
        employees: list[Employee]

    schema = ExtractionSchema.from_pydantic(Company)
    assert schema.records is not None
    assert schema.records.records["Company"].fields["employees"].type == "list"

    result = Extractor(adapter=FakeAdapter()).structure(
        "Acme has Ada, an engineer.",
        Company,
    )
    assert result.records[0].type == "Company"


def test_json_schema_import():
    schema = ExtractionSchema.from_json_schema(
        {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "full name"},
                "score": {"type": "number"},
            },
            "required": ["name"],
        },
        record_name="person",
    )
    assert schema.records is not None
    assert schema.records.records["person"].fields["name"].required is True
    assert schema.to_json_schema(record_name="person")["type"] == "object"


def test_attributes_in_schema():
    schema = ExtractionSchema(
        records=records({"contact": record(fields={"name": field("string", "name")})}),
        attributes=attributes(
            {"sentiment": AttributeSpec("sentiment", choices=("positive", "negative"))}
        ),
    )
    assert "attributes" in schema.tasks
    assert schema.to_dict()["attributes"]["sentiment"]["choices"] == ["positive", "negative"]


def test_entity_only_adapter_is_accepted_by_runtime():
    # Sanity check that the new protocol validation does not require a joint extract.
    Extractor(adapter=EntityOnlyAdapter())
