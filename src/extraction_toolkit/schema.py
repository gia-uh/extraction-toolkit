"""The caller-facing extraction schema.

Every records extraction is schema-first. The schema describes what to extract;
the model adapter decides how (a ``fields`` decoder assembles records in the
adapter, a ``head`` decoder reads a record head from the graph).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from .errors import InvalidSchemaError

FieldType = Literal["string", "number", "date", "bool", "enum"]
FieldMode = Literal["verbatim", "normalize"]
Cardinality = Literal["one", "many"]

_FIELD_TYPES = {"string", "number", "date", "bool", "enum"}
_FIELD_MODES = {"verbatim", "normalize"}
_CARDINALITIES = {"one", "many"}


@dataclass(frozen=True)
class FieldSpec:
    """One field of a record schema."""

    type: FieldType
    description: str
    required: bool = False
    mode: FieldMode = "verbatim"
    choices: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.type not in _FIELD_TYPES:
            raise InvalidSchemaError(
                f"field type must be one of {sorted(_FIELD_TYPES)}, got {self.type!r}"
            )
        if not isinstance(self.description, str) or not self.description.strip():
            raise InvalidSchemaError("every field needs a non-empty description")
        if self.mode not in _FIELD_MODES:
            raise InvalidSchemaError(
                f"field mode must be one of {sorted(_FIELD_MODES)}, got {self.mode!r}"
            )
        if self.type == "enum":
            if not self.choices:
                raise InvalidSchemaError("an enum field needs a non-empty choices tuple")
        elif self.choices is not None:
            raise InvalidSchemaError("choices are only valid for enum fields")
        if self.choices is not None:
            choices = tuple(str(choice) for choice in self.choices)
            if any(not choice.strip() for choice in choices):
                raise InvalidSchemaError("enum choices must be non-empty strings")
            object.__setattr__(self, "choices", choices)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "type": self.type,
            "description": self.description,
            "required": self.required,
            "mode": self.mode,
        }
        if self.choices is not None:
            payload["choices"] = list(self.choices)
        return payload


@dataclass(frozen=True)
class RecordSpec:
    """A caller-defined record type."""

    fields: Mapping[str, FieldSpec]
    cardinality: Cardinality = "one"
    anchor: str | None = None
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.fields, Mapping) or not self.fields:
            raise InvalidSchemaError("a record needs at least one field")
        normalized: dict[str, FieldSpec] = {}
        for name, spec in self.fields.items():
            if not isinstance(name, str) or not name.strip():
                raise InvalidSchemaError("record field names must be non-empty strings")
            if not isinstance(spec, FieldSpec):
                raise InvalidSchemaError(f"record field {name!r} must be a FieldSpec")
            normalized[name] = spec
        if self.cardinality not in _CARDINALITIES:
            raise InvalidSchemaError(
                f"cardinality must be one of {sorted(_CARDINALITIES)}, got {self.cardinality!r}"
            )
        if self.anchor is not None and self.anchor not in normalized:
            raise InvalidSchemaError(f"anchor {self.anchor!r} is not a field of this record")
        object.__setattr__(self, "fields", normalized)

    def to_dict(self) -> dict[str, Any]:
        return {
            "fields": {name: spec.to_dict() for name, spec in self.fields.items()},
            "cardinality": self.cardinality,
            "anchor": self.anchor,
            "description": self.description,
        }


@dataclass(frozen=True)
class EntitySchema:
    """``label -> description`` queries for entity extraction."""

    labels: Mapping[str, str]

    def __post_init__(self) -> None:
        if not isinstance(self.labels, Mapping) or not self.labels:
            raise InvalidSchemaError("entities needs at least one label")
        normalized: dict[str, str] = {}
        for label, description in self.labels.items():
            if not isinstance(label, str) or not label.strip():
                raise InvalidSchemaError("entity labels must be non-empty strings")
            if not isinstance(description, str):
                raise InvalidSchemaError(f"entity description for {label!r} must be a string")
            normalized[label] = description
        object.__setattr__(self, "labels", normalized)

    def to_dict(self) -> dict[str, Any]:
        return {"entities": dict(self.labels)}


@dataclass(frozen=True)
class RelationSpec:
    """One relation type, defined by its head and tail entity labels."""

    head: str
    tail: str
    from_entities: bool = False
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.head, str) or not self.head.strip():
            raise InvalidSchemaError("relation head must be a non-empty entity label")
        if not isinstance(self.tail, str) or not self.tail.strip():
            raise InvalidSchemaError("relation tail must be a non-empty entity label")

    def to_dict(self) -> dict[str, Any]:
        return {
            "head": self.head,
            "tail": self.tail,
            "from_entities": self.from_entities,
            "description": self.description,
        }


@dataclass(frozen=True)
class RelationSchema:
    """``relation label -> RelationSpec``."""

    relations: Mapping[str, RelationSpec]

    def __post_init__(self) -> None:
        if not isinstance(self.relations, Mapping) or not self.relations:
            raise InvalidSchemaError("relations needs at least one relation")
        normalized: dict[str, RelationSpec] = {}
        for label, spec in self.relations.items():
            if not isinstance(label, str) or not label.strip():
                raise InvalidSchemaError("relation labels must be non-empty strings")
            if not isinstance(spec, RelationSpec):
                raise InvalidSchemaError(f"relation {label!r} must be a RelationSpec")
            normalized[label] = spec
        object.__setattr__(self, "relations", normalized)

    def to_dict(self) -> dict[str, Any]:
        return {"relations": {label: spec.to_dict() for label, spec in self.relations.items()}}


@dataclass(frozen=True)
class RecordSchema:
    """``record type -> RecordSpec``."""

    records: Mapping[str, RecordSpec]

    def __post_init__(self) -> None:
        if not isinstance(self.records, Mapping) or not self.records:
            raise InvalidSchemaError("records needs at least one record type")
        normalized: dict[str, RecordSpec] = {}
        for name, spec in self.records.items():
            if not isinstance(name, str) or not name.strip():
                raise InvalidSchemaError("record type names must be non-empty strings")
            if not isinstance(spec, RecordSpec):
                raise InvalidSchemaError(f"record {name!r} must be a RecordSpec")
            normalized[name] = spec
        object.__setattr__(self, "records", normalized)

    def to_dict(self) -> dict[str, Any]:
        return {"records": {name: spec.to_dict() for name, spec in self.records.items()}}


@dataclass(frozen=True)
class ExtractionSchema:
    """The complete schema for one extraction call."""

    entities: EntitySchema | None = None
    relations: RelationSchema | None = None
    records: RecordSchema | None = None

    def __post_init__(self) -> None:
        if self.entities is None and self.relations is None and self.records is None:
            raise InvalidSchemaError("a schema needs entities, relations or records")
        if self.entities is not None and not isinstance(self.entities, EntitySchema):
            raise InvalidSchemaError("schema.entities must be an EntitySchema")
        if self.relations is not None and not isinstance(self.relations, RelationSchema):
            raise InvalidSchemaError("schema.relations must be a RelationSchema")
        if self.records is not None and not isinstance(self.records, RecordSchema):
            raise InvalidSchemaError("schema.records must be a RecordSchema")

    @property
    def tasks(self) -> tuple[str, ...]:
        tasks: list[str] = []
        if self.entities is not None:
            tasks.append("entities")
        if self.relations is not None:
            tasks.append("relations")
        if self.records is not None:
            tasks.append("records")
        return tuple(tasks)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if self.entities is not None:
            payload.update(self.entities.to_dict())
        if self.relations is not None:
            payload.update(self.relations.to_dict())
        if self.records is not None:
            payload.update(self.records.to_dict())
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExtractionSchema:
        """Build a schema from the JSON/YAML shape used by CLI and REST."""
        if isinstance(data, ExtractionSchema):
            return data
        if not isinstance(data, Mapping):
            raise InvalidSchemaError("schema must be a mapping")

        entity_schema: EntitySchema | None = None
        relation_schema: RelationSchema | None = None
        record_schema: RecordSchema | None = None

        if data.get("entities") is not None:
            raw_entities = data["entities"]
            if isinstance(raw_entities, Mapping):
                entity_schema = entities(dict(raw_entities))
            elif isinstance(raw_entities, Sequence) and not isinstance(raw_entities, (str, bytes)):
                entity_schema = entities({str(label): str(label) for label in raw_entities})
            else:
                raise InvalidSchemaError("entities must be a mapping or a sequence of labels")

        if data.get("relations") is not None:
            raw_relations = data["relations"]
            if not isinstance(raw_relations, Mapping):
                raise InvalidSchemaError("relations must be a mapping")
            parsed_relations: dict[str, RelationSpec] = {}
            for label, value in raw_relations.items():
                if isinstance(value, RelationSpec):
                    parsed_relations[str(label)] = value
                elif isinstance(value, Mapping):
                    parsed_relations[str(label)] = relation(
                        str(value.get("head") or ""),
                        str(value.get("tail") or ""),
                        from_entities=bool(value.get("from_entities", False)),
                        description=str(value.get("description") or ""),
                    )
                else:
                    raise InvalidSchemaError(f"relation {label!r} must be a mapping")
            relation_schema = relations(parsed_relations)

        if data.get("records") is not None:
            raw_records = data["records"]
            if not isinstance(raw_records, Mapping):
                raise InvalidSchemaError("records must be a mapping")
            parsed_records: dict[str, RecordSpec] = {}
            for name, value in raw_records.items():
                if isinstance(value, RecordSpec):
                    parsed_records[str(name)] = value
                elif isinstance(value, Mapping):
                    raw_fields = value.get("fields")
                    if not isinstance(raw_fields, Mapping) or not raw_fields:
                        raise InvalidSchemaError(f"record {name!r} needs a fields mapping")
                    parsed_fields: dict[str, FieldSpec] = {}
                    for field_name, field_value in raw_fields.items():
                        if isinstance(field_value, FieldSpec):
                            parsed_fields[str(field_name)] = field_value
                        elif isinstance(field_value, Mapping):
                            parsed_fields[str(field_name)] = field(
                                str(field_value.get("type") or "string"),
                                str(field_value.get("description") or ""),
                                required=bool(field_value.get("required", False)),
                                mode=str(field_value.get("mode") or "verbatim"),
                                choices=tuple(field_value["choices"])
                                if field_value.get("choices") is not None
                                else None,
                            )
                        else:
                            raise InvalidSchemaError(
                                f"field {field_name!r} of record {name!r} must be a mapping"
                            )
                    parsed_records[str(name)] = record(
                        parsed_fields,
                        cardinality=str(value.get("cardinality") or "one"),
                        anchor=value.get("anchor"),
                        description=str(value.get("description") or ""),
                    )
                else:
                    raise InvalidSchemaError(f"record {name!r} must be a mapping")
            record_schema = records(parsed_records)

        return cls(entities=entity_schema, relations=relation_schema, records=record_schema)


type SchemaInput = ExtractionSchema | Mapping[str, Any]


def field(
    type: FieldType,
    description: str,
    *,
    required: bool = False,
    mode: FieldMode = "verbatim",
    choices: tuple[str, ...] | None = None,
) -> FieldSpec:
    """Build one record field."""
    return FieldSpec(
        type=type,
        description=description,
        required=required,
        mode=mode,
        choices=choices,
    )


def record(
    fields: Mapping[str, FieldSpec],
    *,
    cardinality: Cardinality = "one",
    anchor: str | None = None,
    description: str = "",
) -> RecordSpec:
    """Build one record type."""
    return RecordSpec(
        fields=fields,
        cardinality=cardinality,
        anchor=anchor,
        description=description,
    )


def entities(mapping: Mapping[str, str]) -> EntitySchema:
    """Build the entity label -> description mapping."""
    return EntitySchema(labels=mapping)


def relation(
    head: str,
    tail: str,
    *,
    from_entities: bool = False,
    description: str = "",
) -> RelationSpec:
    """Build one relation type."""
    return RelationSpec(
        head=head,
        tail=tail,
        from_entities=from_entities,
        description=description,
    )


def relations(mapping: Mapping[str, RelationSpec]) -> RelationSchema:
    """Build the relation label -> spec mapping."""
    return RelationSchema(relations=mapping)


def records(mapping: Mapping[str, RecordSpec]) -> RecordSchema:
    """Build the record type -> spec mapping."""
    return RecordSchema(records=mapping)


def schema(
    *,
    entities: Mapping[str, str] | None = None,
    relations: Mapping[str, RelationSpec] | None = None,
    records: Mapping[str, RecordSpec] | None = None,
) -> ExtractionSchema:
    """Build a complete extraction schema."""
    return ExtractionSchema(
        entities=EntitySchema(entities) if entities is not None else None,
        relations=RelationSchema(relations) if relations is not None else None,
        records=RecordSchema(records) if records is not None else None,
    )


def normalize_schema(value: SchemaInput | EntitySchema | RelationSchema | RecordSchema | None) -> ExtractionSchema:
    """Accept a complete schema, one typed section, or the JSON/YAML mapping form."""
    if value is None:
        raise InvalidSchemaError("an extraction schema is required")
    if isinstance(value, ExtractionSchema):
        return value
    if isinstance(value, EntitySchema):
        return ExtractionSchema(entities=value)
    if isinstance(value, RelationSchema):
        return ExtractionSchema(relations=value)
    if isinstance(value, RecordSchema):
        return ExtractionSchema(records=value)
    return ExtractionSchema.from_dict(value)


__all__ = [
    "Cardinality",
    "EntitySchema",
    "ExtractionSchema",
    "FieldMode",
    "FieldSpec",
    "FieldType",
    "RecordSchema",
    "RecordSpec",
    "RelationSchema",
    "RelationSpec",
    "SchemaInput",
    "entities",
    "field",
    "normalize_schema",
    "record",
    "relation",
    "relations",
    "schema",
]
