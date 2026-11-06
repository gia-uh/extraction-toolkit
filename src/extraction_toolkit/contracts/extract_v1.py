"""Versioned extraction wire contract (v1).

The programmatic core is the superset. These models are the transport projection
of ``ExtractionSchema``, ``Extraction`` and ``Usage``; no inference logic lives
here.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..results import Extraction
from ..schema import (
    ExtractionSchema,
    FieldSpec,
    RecordSpec,
    RelationSpec,
)
from ..schema import (
    record as record_type,
)
from ..schema import (
    schema as build_schema,
)
from .common import WireUsage

FieldType = Literal["string", "number", "date", "bool", "enum"]
FieldMode = Literal["verbatim", "normalize"]
Cardinality = Literal["one", "many"]
RecordMode = Literal["fields", "head"]


class FieldSpecModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: FieldType = "string"
    description: str = Field(min_length=1)
    required: bool = False
    mode: FieldMode = "verbatim"
    choices: tuple[str, ...] | None = None


class RecordSpecModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fields: dict[str, FieldSpecModel] = Field(min_length=1)
    cardinality: Cardinality = "one"
    anchor: str | None = None
    description: str = ""


class RelationSpecModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    head: str = Field(min_length=1)
    tail: str = Field(min_length=1)
    from_entities: bool = False
    description: str = ""


class ExtractSchemaModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entities: dict[str, str] | None = None
    relations: dict[str, RelationSpecModel] | None = None
    records: dict[str, RecordSpecModel] | None = None

    @model_validator(mode="after")
    def _at_least_one(self) -> ExtractSchemaModel:
        if self.entities is None and self.relations is None and self.records is None:
            raise ValueError("a schema needs entities, relations or records")
        return self

    def to_domain(self) -> ExtractionSchema:
        return build_schema(
            entities=self.entities,
            relations={
                label: relation_spec_from_model(spec)
                for label, spec in (self.relations or {}).items()
            }
            or None,
            records={
                name: record_spec_from_model(spec)
                for name, spec in (self.records or {}).items()
            }
            or None,
        )


class ExtractRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str | None = None
    variant: str | None = None
    text: str = Field(min_length=1)
    schema: ExtractSchemaModel
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    record_mode: RecordMode | None = None
    strict: bool = False


class ExtractBatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requests: list[ExtractRequest] = Field(min_length=1, max_length=64)


class EntityModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    label: str
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    score: float
    score_kind: str = "sigmoid"


class RelationModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    head: EntityModel
    tail: EntityModel
    label: str
    score: float


class RecordModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str
    fields: dict[str, object]
    evidence: dict[str, list[EntityModel]] = Field(default_factory=dict)
    score: float | None = None


class ExtractResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    variant: str | None = None
    adapter: str | None = None
    record_mode: RecordMode | None = None
    entities: list[EntityModel] = Field(default_factory=list)
    relations: list[RelationModel] = Field(default_factory=list)
    records: list[RecordModel] = Field(default_factory=list)
    usage: WireUsage
    latency_ms: float | None = None
    warnings: list[str] = Field(default_factory=list)
    request_id: str | None = None
    truncated: bool = False


class ExtractBatchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    results: list[ExtractResponse] = Field(default_factory=list)


def relation_spec_from_model(spec: RelationSpecModel) -> RelationSpec:
    return RelationSpec(
        head=spec.head,
        tail=spec.tail,
        from_entities=spec.from_entities,
        description=spec.description,
    )


def record_spec_from_model(spec: RecordSpecModel) -> RecordSpec:
    fields: dict[str, FieldSpec] = {}
    for name, field_model in spec.fields.items():
        fields[name] = FieldSpec(
            type=field_model.type,
            description=field_model.description,
            required=field_model.required,
            mode=field_model.mode,
            choices=field_model.choices,
        )
    return record_type(
        fields,
        cardinality=spec.cardinality,
        anchor=spec.anchor,
        description=spec.description,
    )


def schema_to_model(schema: ExtractionSchema) -> ExtractSchemaModel:
    return ExtractSchemaModel(
        entities=dict(schema.entities.labels) if schema.entities is not None else None,
        relations=(
            {
                label: RelationSpecModel(
                    head=spec.head,
                    tail=spec.tail,
                    from_entities=spec.from_entities,
                    description=spec.description,
                )
                for label, spec in schema.relations.relations.items()
            }
            if schema.relations is not None
            else None
        ),
        records=(
            {
                name: RecordSpecModel(
                    fields={
                        field_name: FieldSpecModel(
                            type=field_spec.type,
                            description=field_spec.description,
                            required=field_spec.required,
                            mode=field_spec.mode,
                            choices=field_spec.choices,
                        )
                        for field_name, field_spec in spec.fields.items()
                    },
                    cardinality=spec.cardinality,
                    anchor=spec.anchor,
                    description=spec.description,
                )
                for name, spec in schema.records.records.items()
            }
            if schema.records is not None
            else None
        ),
    )


def response_from_extraction(result: Extraction) -> ExtractResponse:
    return ExtractResponse.model_validate(result.to_payload())


__all__ = [
    "Cardinality",
    "EntityModel",
    "ExtractBatchRequest",
    "ExtractBatchResponse",
    "ExtractRequest",
    "ExtractResponse",
    "ExtractSchemaModel",
    "FieldMode",
    "FieldSpecModel",
    "FieldType",
    "RecordMode",
    "RecordModel",
    "RecordSpecModel",
    "RelationModel",
    "RelationSpecModel",
    "record_spec_from_model",
    "relation_spec_from_model",
    "response_from_extraction",
    "schema_to_model",
]
