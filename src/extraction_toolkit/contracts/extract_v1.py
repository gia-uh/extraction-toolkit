"""Versioned extraction wire contract (v1)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..options import ExtractionOptions
from ..results import Extraction
from ..schema import (
    AttributeSpec,
    ExtractionSchema,
    FieldSpec,
    RecordSpec,
    RelationSpec,
)
from ..schema import record as record_type
from ..schema import schema as build_schema
from .common import WireUsage

FieldType = Literal["string", "number", "date", "bool", "enum", "record", "list"]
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
    record: RecordSpecModel | None = None
    items: FieldSpecModel | None = None


class RecordSpecModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fields: dict[str, FieldSpecModel] = Field(min_length=1)
    cardinality: Cardinality = "one"
    anchor: str | None = None
    description: str = ""


class RelationSpecModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    head: str = ""
    tail: str = ""
    description: str = ""


class AttributeSpecModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1)
    choices: tuple[str, ...] | None = None
    description: str = ""
    applies_to: tuple[str, ...] = ()


class ExtractSchemaModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entities: dict[str, str] | None = None
    relations: dict[str, RelationSpecModel] | None = None
    records: dict[str, RecordSpecModel] | None = None
    attributes: dict[str, AttributeSpecModel] | None = None

    @model_validator(mode="after")
    def _at_least_one(self) -> ExtractSchemaModel:
        if (
            self.entities is None
            and self.relations is None
            and self.records is None
            and self.attributes is None
        ):
            raise ValueError("a schema needs entities, relations, records or attributes")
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
            attributes={
                label: attribute_spec_from_model(label, spec)
                for label, spec in (self.attributes or {}).items()
            }
            or None,
        )


class ExtractionOptionsModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entity_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    relation_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    record_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    attribute_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    argument_threshold: float = Field(default=0.2, ge=0.0, le=1.0)
    label_thresholds: dict[str, float] = Field(default_factory=dict)
    strict: bool = False
    batch_size: int | None = Field(default=None, gt=0)
    record_mode: RecordMode | None = None

    def to_domain(self) -> ExtractionOptions:
        return ExtractionOptions(
            entity_threshold=self.entity_threshold,
            relation_threshold=self.relation_threshold,
            record_threshold=self.record_threshold,
            attribute_threshold=self.attribute_threshold,
            argument_threshold=self.argument_threshold,
            label_thresholds=self.label_thresholds,
            strict=self.strict,
            batch_size=self.batch_size,
            record_mode=self.record_mode,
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
    options: ExtractionOptionsModel | None = None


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


class AttributeModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    value: object
    entity: EntityModel | None = None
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
    attributes: list[AttributeModel] = Field(default_factory=list)
    usage: WireUsage
    latency_ms: float | None = None
    warnings: list[str] = Field(default_factory=list)
    request_id: str | None = None
    truncated: bool = False


class ExtractBatchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    results: list[ExtractResponse] = Field(default_factory=list)


def relation_spec_from_model(spec: RelationSpecModel) -> RelationSpec:
    return RelationSpec(head=spec.head, tail=spec.tail, description=spec.description)


def attribute_spec_from_model(label: str, spec: AttributeSpecModel) -> AttributeSpec:
    return AttributeSpec(
        label=spec.label or label,
        choices=spec.choices,
        description=spec.description,
        applies_to=spec.applies_to,
    )


def record_spec_from_model(spec: RecordSpecModel) -> RecordSpec:
    return record_type(
        {name: field_spec_from_model(field_model) for name, field_model in spec.fields.items()},
        cardinality=spec.cardinality,
        anchor=spec.anchor,
        description=spec.description,
    )


def field_spec_from_model(spec: FieldSpecModel) -> FieldSpec:
    return FieldSpec(
        type=spec.type,
        description=spec.description,
        required=spec.required,
        mode=spec.mode,
        choices=spec.choices,
        record=record_spec_from_model(spec.record) if spec.record is not None else None,
        items=field_spec_from_model(spec.items) if spec.items is not None else None,
    )


def field_spec_to_model(spec: FieldSpec) -> FieldSpecModel:
    return FieldSpecModel(
        type=spec.type,
        description=spec.description,
        required=spec.required,
        mode=spec.mode,
        choices=spec.choices,
        record=record_spec_to_model(spec.record) if spec.record is not None else None,
        items=field_spec_to_model(spec.items) if spec.items is not None else None,
    )


def record_spec_to_model(spec: RecordSpec) -> RecordSpecModel:
    return RecordSpecModel(
        fields={name: field_spec_to_model(field_spec) for name, field_spec in spec.fields.items()},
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
                    description=spec.description,
                )
                for label, spec in schema.relations.relations.items()
            }
            if schema.relations is not None
            else None
        ),
        records=(
            {name: record_spec_to_model(spec) for name, spec in schema.records.records.items()}
            if schema.records is not None
            else None
        ),
        attributes=(
            {
                label: AttributeSpecModel(
                    label=spec.label,
                    choices=spec.choices,
                    description=spec.description,
                    applies_to=spec.applies_to,
                )
                for label, spec in schema.attributes.attributes.items()
            }
            if schema.attributes is not None
            else None
        ),
    )


def response_from_extraction(result: Extraction) -> ExtractResponse:
    return ExtractResponse.model_validate(result.to_payload())


FieldSpecModel.model_rebuild()
RecordSpecModel.model_rebuild()
ExtractSchemaModel.model_rebuild()

__all__ = [
    "AttributeModel",
    "AttributeSpecModel",
    "Cardinality",
    "EntityModel",
    "ExtractBatchRequest",
    "ExtractBatchResponse",
    "ExtractRequest",
    "ExtractResponse",
    "ExtractSchemaModel",
    "ExtractionOptionsModel",
    "FieldMode",
    "FieldSpecModel",
    "FieldType",
    "RecordMode",
    "RecordModel",
    "RecordSpecModel",
    "RelationModel",
    "RelationSpecModel",
    "attribute_spec_from_model",
    "field_spec_from_model",
    "field_spec_to_model",
    "record_spec_from_model",
    "record_spec_to_model",
    "relation_spec_from_model",
    "response_from_extraction",
    "schema_to_model",
]
