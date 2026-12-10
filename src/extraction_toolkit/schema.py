"""The caller-facing extraction schema.

The schema is the contract: entities, relations, records and span attributes.
It is deliberately close to the UIE/GLiNER2 schema vocabulary, while remaining a
plain Python data structure that can be built from JSON Schema or Pydantic.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from .errors import InvalidSchemaError

FieldType = Literal["string", "number", "date", "bool", "enum", "record", "list"]
FieldMode = Literal["verbatim", "normalize"]
Cardinality = Literal["one", "many"]

_FIELD_TYPES = {"string", "number", "date", "bool", "enum", "record", "list"}
_SCALAR_FIELD_TYPES = {"string", "number", "date", "bool", "enum"}
_FIELD_MODES = {"verbatim", "normalize"}
_CARDINALITIES = {"one", "many"}


@dataclass(frozen=True)
class FieldSpec:
    """One field of a record schema.

    ``record`` and ``items`` make the schema recursive, so hierarchical records
    (company -> departments -> employees) can be represented without a separate
    schema language.
    """

    type: FieldType
    description: str
    required: bool = False
    mode: FieldMode = "verbatim"
    choices: tuple[str, ...] | None = None
    record: RecordSpec | None = None
    items: FieldSpec | None = None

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
            if self.record is not None or self.items is not None:
                raise InvalidSchemaError("enum fields cannot contain record/items")
        elif self.type == "record":
            if not isinstance(self.record, RecordSpec):
                raise InvalidSchemaError("record fields need a RecordSpec in `record`")
            if self.choices is not None or self.items is not None:
                raise InvalidSchemaError("record fields cannot contain choices/items")
        elif self.type == "list":
            if not isinstance(self.items, FieldSpec):
                raise InvalidSchemaError("list fields need a FieldSpec in `items`")
            if self.choices is not None or self.record is not None:
                raise InvalidSchemaError("list fields cannot contain choices/record")
        else:
            if self.record is not None or self.items is not None or self.choices is not None:
                raise InvalidSchemaError(
                    f"{self.type} fields cannot contain choices/record/items"
                )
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
        if self.record is not None:
            payload["record"] = self.record.to_dict()
        if self.items is not None:
            payload["items"] = self.items.to_dict()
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
    """One relation type, defined by optional head/tail entity labels."""

    head: str = ""
    tail: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.head, str):
            raise InvalidSchemaError("relation head must be a string")
        if not isinstance(self.tail, str):
            raise InvalidSchemaError("relation tail must be a string")

    def to_dict(self) -> dict[str, Any]:
        return {
            "head": self.head,
            "tail": self.tail,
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
class AttributeSpec:
    """A span attribute such as sentiment attached to an entity label."""

    label: str
    choices: tuple[str, ...] | None = None
    description: str = ""
    applies_to: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or not self.label.strip():
            raise InvalidSchemaError("attribute labels must be non-empty strings")
        if self.choices is not None:
            choices = tuple(str(choice) for choice in self.choices)
            if not choices or any(not choice.strip() for choice in choices):
                raise InvalidSchemaError("attribute choices must be non-empty strings")
            object.__setattr__(self, "choices", choices)
        object.__setattr__(
            self,
            "applies_to",
            tuple(str(label) for label in self.applies_to),
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "label": self.label,
            "description": self.description,
            "applies_to": list(self.applies_to),
        }
        if self.choices is not None:
            payload["choices"] = list(self.choices)
        return payload


@dataclass(frozen=True)
class AttributeSchema:
    """``attribute label -> AttributeSpec``."""

    attributes: Mapping[str, AttributeSpec]

    def __post_init__(self) -> None:
        if not isinstance(self.attributes, Mapping) or not self.attributes:
            raise InvalidSchemaError("attributes needs at least one attribute")
        normalized: dict[str, AttributeSpec] = {}
        for label, spec in self.attributes.items():
            if not isinstance(label, str) or not label.strip():
                raise InvalidSchemaError("attribute labels must be non-empty strings")
            if not isinstance(spec, AttributeSpec):
                raise InvalidSchemaError(f"attribute {label!r} must be an AttributeSpec")
            normalized[label] = spec
        object.__setattr__(self, "attributes", normalized)

    def to_dict(self) -> dict[str, Any]:
        return {
            "attributes": {
                label: spec.to_dict() for label, spec in self.attributes.items()
            }
        }


@dataclass(frozen=True)
class ExtractionSchema:
    """The complete schema for one extraction call."""

    entities: EntitySchema | None = None
    relations: RelationSchema | None = None
    records: RecordSchema | None = None
    attributes: AttributeSchema | None = None

    def __post_init__(self) -> None:
        if (
            self.entities is None
            and self.relations is None
            and self.records is None
            and self.attributes is None
        ):
            raise InvalidSchemaError("a schema needs entities, relations, records or attributes")
        if self.entities is not None and not isinstance(self.entities, EntitySchema):
            raise InvalidSchemaError("schema.entities must be an EntitySchema")
        if self.relations is not None and not isinstance(self.relations, RelationSchema):
            raise InvalidSchemaError("schema.relations must be a RelationSchema")
        if self.records is not None and not isinstance(self.records, RecordSchema):
            raise InvalidSchemaError("schema.records must be a RecordSchema")
        if self.attributes is not None and not isinstance(self.attributes, AttributeSchema):
            raise InvalidSchemaError("schema.attributes must be an AttributeSchema")

    @property
    def tasks(self) -> tuple[str, ...]:
        tasks: list[str] = []
        if self.entities is not None:
            tasks.append("entities")
        if self.relations is not None:
            tasks.append("relations")
        if self.records is not None:
            tasks.append("records")
        if self.attributes is not None:
            tasks.append("attributes")
        return tuple(tasks)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if self.entities is not None:
            payload.update(self.entities.to_dict())
        if self.relations is not None:
            payload.update(self.relations.to_dict())
        if self.records is not None:
            payload.update(self.records.to_dict())
        if self.attributes is not None:
            payload.update(self.attributes.to_dict())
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
        attribute_schema: AttributeSchema | None = None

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
            if isinstance(raw_relations, Sequence) and not isinstance(
                raw_relations, (str, bytes)
            ):
                raw_relations = {
                    str(label): {"description": str(label)} for label in raw_relations
                }
            if not isinstance(raw_relations, Mapping):
                raise InvalidSchemaError("relations must be a mapping or a sequence")
            parsed_relations: dict[str, RelationSpec] = {}
            for label, value in raw_relations.items():
                if isinstance(value, RelationSpec):
                    parsed_relations[str(label)] = value
                elif isinstance(value, Mapping):
                    parsed_relations[str(label)] = relation(
                        str(value.get("head") or ""),
                        str(value.get("tail") or ""),
                        description=str(value.get("description") or ""),
                    )
                elif isinstance(value, str):
                    parsed_relations[str(label)] = relation(description=value)
                else:
                    raise InvalidSchemaError(f"relation {label!r} must be a mapping or string")
            relation_schema = relations(parsed_relations)

        if data.get("records") is not None or data.get("structures") is not None:
            raw_records = data.get("records") or data.get("structures")
            if not isinstance(raw_records, Mapping):
                raise InvalidSchemaError("records must be a mapping")
            record_schema = records(
                {
                    str(name): _record_spec_from_mapping(str(name), value)
                    for name, value in raw_records.items()
                }
            )

        if data.get("attributes") is not None:
            raw_attributes = data["attributes"]
            if not isinstance(raw_attributes, Mapping):
                raise InvalidSchemaError("attributes must be a mapping")
            parsed_attributes: dict[str, AttributeSpec] = {}
            for label, value in raw_attributes.items():
                if isinstance(value, AttributeSpec):
                    parsed_attributes[str(label)] = value
                elif isinstance(value, Mapping):
                    parsed_attributes[str(label)] = AttributeSpec(
                        label=str(value.get("label") or label),
                        choices=tuple(value["choices"]) if value.get("choices") else None,
                        description=str(value.get("description") or ""),
                        applies_to=tuple(value.get("applies_to") or ()),
                    )
                elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                    parsed_attributes[str(label)] = AttributeSpec(
                        label=str(label),
                        choices=tuple(str(item) for item in value),
                    )
                else:
                    raise InvalidSchemaError(f"attribute {label!r} must be a mapping or list")
            attribute_schema = attributes(parsed_attributes)

        return cls(
            entities=entity_schema,
            relations=relation_schema,
            records=record_schema,
            attributes=attribute_schema,
        )

    @classmethod
    def from_gliner2(cls, data: Mapping[str, Any]) -> ExtractionSchema:
        """Best-effort import of GLiNER2's schema dictionary."""
        return cls.from_dict(data)

    @classmethod
    def from_uie(cls, data: Mapping[str, Any]) -> ExtractionSchema:
        """Best-effort import of a UIE-style entity/relation schema."""
        return cls.from_dict(data)

    @classmethod
    def from_json_schema(
        cls,
        data: Mapping[str, Any],
        *,
        record_name: str = "record",
    ) -> ExtractionSchema:
        """Import a JSON Schema object as one record type."""
        if data.get("type") not in (None, "object"):
            raise InvalidSchemaError("the top-level JSON Schema must be an object")
        properties = data.get("properties")
        if not isinstance(properties, Mapping) or not properties:
            raise InvalidSchemaError("JSON Schema object needs properties")
        required = set(data.get("required") or ())
        fields: dict[str, FieldSpec] = {}
        for name, prop in properties.items():
            if not isinstance(prop, Mapping):
                raise InvalidSchemaError(f"JSON Schema property {name!r} must be an object")
            fields[str(name)] = _field_from_json_schema(
                prop,
                required=str(name) in required,
                fallback_description=str(name),
            )
        return cls(records=records({record_name: record(fields)}))

    @classmethod
    def from_pydantic(cls, model: type[Any]) -> ExtractionSchema:
        """Import a Pydantic model as one record type."""
        if not hasattr(model, "model_json_schema"):
            raise InvalidSchemaError("from_pydantic needs a Pydantic model class")
        return cls.from_json_schema(model.model_json_schema(), record_name=model.__name__)

    def to_gliner2(self) -> dict[str, Any]:
        return self.to_dict()

    def to_uie(self) -> dict[str, Any]:
        return self.to_dict()

    def to_json_schema(self, *, record_name: str | None = None) -> dict[str, Any]:
        if self.records is None:
            raise InvalidSchemaError("to_json_schema needs a records section")
        name = record_name or next(iter(self.records.records))
        spec = self.records.records[name]
        return _record_to_json_schema(spec, title=name)


type SchemaInput = (
    ExtractionSchema
    | EntitySchema
    | RelationSchema
    | RecordSchema
    | AttributeSchema
    | Mapping[str, Any]
)


def field(
    type: FieldType,
    description: str,
    *,
    required: bool = False,
    mode: FieldMode = "verbatim",
    choices: tuple[str, ...] | None = None,
    record: RecordSpec | None = None,
    items: FieldSpec | None = None,
) -> FieldSpec:
    """Build one record field."""
    return FieldSpec(
        type=type,
        description=description,
        required=required,
        mode=mode,
        choices=choices,
        record=record,
        items=items,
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
    head: str = "",
    tail: str = "",
    *,
    description: str = "",
) -> RelationSpec:
    """Build one relation type."""
    return RelationSpec(head=head, tail=tail, description=description)


def relations(mapping: Mapping[str, RelationSpec]) -> RelationSchema:
    """Build the relation label -> spec mapping."""
    return RelationSchema(relations=mapping)


def records(mapping: Mapping[str, RecordSpec]) -> RecordSchema:
    """Build the record type -> spec mapping."""
    return RecordSchema(records=mapping)


def attributes(mapping: Mapping[str, AttributeSpec]) -> AttributeSchema:
    """Build the attribute label -> spec mapping."""
    return AttributeSchema(attributes=mapping)


def schema(
    *,
    entities: Mapping[str, str] | None = None,
    relations: Mapping[str, RelationSpec] | None = None,
    records: Mapping[str, RecordSpec] | None = None,
    attributes: Mapping[str, AttributeSpec] | None = None,
) -> ExtractionSchema:
    """Build a complete extraction schema."""
    return ExtractionSchema(
        entities=EntitySchema(entities) if entities is not None else None,
        relations=RelationSchema(relations) if relations is not None else None,
        records=RecordSchema(records) if records is not None else None,
        attributes=AttributeSchema(attributes) if attributes is not None else None,
    )


def normalize_schema(value: SchemaInput | None) -> ExtractionSchema:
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
    if isinstance(value, AttributeSchema):
        return ExtractionSchema(attributes=value)
    return ExtractionSchema.from_dict(value)


def _record_spec_from_mapping(name: str, value: Any) -> RecordSpec:
    if isinstance(value, RecordSpec):
        return value
    if not isinstance(value, Mapping):
        raise InvalidSchemaError(f"record {name!r} must be a mapping")
    raw_fields = value.get("fields")
    if not isinstance(raw_fields, Mapping) or not raw_fields:
        raise InvalidSchemaError(f"record {name!r} needs a fields mapping")
    parsed_fields = {
        str(field_name): _field_spec_from_value(str(field_name), field_value)
        for field_name, field_value in raw_fields.items()
    }
    return record(
        parsed_fields,
        cardinality=str(value.get("cardinality") or "one"),  # type: ignore[arg-type]
        anchor=value.get("anchor"),
        description=str(value.get("description") or ""),
    )


def _field_spec_from_value(name: str, value: Any) -> FieldSpec:
    if isinstance(value, FieldSpec):
        return value
    if not isinstance(value, Mapping):
        raise InvalidSchemaError(f"field {name!r} must be a mapping")
    raw_type = str(value.get("type") or "string")
    if raw_type == "record":
        raw_record = value.get("record")
        if not isinstance(raw_record, Mapping):
            raise InvalidSchemaError(f"record field {name!r} needs a record mapping")
        nested = _record_spec_from_mapping(name, raw_record)
        return field(
            "record",
            str(value.get("description") or name),
            required=bool(value.get("required", False)),
            mode=str(value.get("mode") or "verbatim"),  # type: ignore[arg-type]
            record=nested,
        )
    if raw_type == "list":
        raw_items = value.get("items")
        if not isinstance(raw_items, Mapping):
            raise InvalidSchemaError(f"list field {name!r} needs an items mapping")
        return field(
            "list",
            str(value.get("description") or name),
            required=bool(value.get("required", False)),
            mode=str(value.get("mode") or "verbatim"),  # type: ignore[arg-type]
            items=_field_spec_from_value(f"{name}_item", raw_items),
        )
    return field(
        raw_type,  # type: ignore[arg-type]
        str(value.get("description") or name),
        required=bool(value.get("required", False)),
        mode=str(value.get("mode") or "verbatim"),  # type: ignore[arg-type]
        choices=tuple(value["choices"]) if value.get("choices") is not None else None,
    )


def _field_from_json_schema(
    prop: Mapping[str, Any],
    *,
    required: bool,
    fallback_description: str,
) -> FieldSpec:
    description = str(prop.get("description") or fallback_description)
    enum = prop.get("enum")
    if enum:
        return field(
            "enum",
            description,
            required=required,
            choices=tuple(str(item) for item in enum),
        )
    raw_type = prop.get("type")
    if raw_type == "object" or "properties" in prop:
        nested = _record_spec_from_json_schema(
            prop,
            name=fallback_description,
        )
        return field("record", description, required=required, record=nested)
    if raw_type == "array":
        items = prop.get("items") or {"type": "string"}
        if not isinstance(items, Mapping):
            raise InvalidSchemaError(f"JSON Schema array {fallback_description!r} needs items")
        item_spec = _field_from_json_schema(
            items,
            required=False,
            fallback_description=f"{fallback_description}_item",
        )
        return field("list", description, required=required, items=item_spec)
    mapping = {
        "integer": "number",
        "number": "number",
        "boolean": "bool",
        "string": "string",
        None: "string",
    }
    return field(
        mapping.get(str(raw_type) if raw_type is not None else None, "string"),  # type: ignore[arg-type]
        description,
        required=required,
    )


def _record_spec_from_json_schema(prop: Mapping[str, Any], *, name: str) -> RecordSpec:
    properties = prop.get("properties")
    if not isinstance(properties, Mapping) or not properties:
        raise InvalidSchemaError(f"JSON Schema object {name!r} needs properties")
    required = set(prop.get("required") or ())
    fields = {
        str(field_name): _field_from_json_schema(
            field_prop,
            required=str(field_name) in required,
            fallback_description=str(field_name),
        )
        for field_name, field_prop in properties.items()
        if isinstance(field_prop, Mapping)
    }
    return record(fields, description=str(prop.get("description") or ""))


def _record_to_json_schema(spec: RecordSpec, *, title: str) -> dict[str, Any]:
    properties: dict[str, Any] = {}
    required: list[str] = []
    for name, field_spec in spec.fields.items():
        properties[name] = _field_to_json_schema(field_spec)
        if field_spec.required:
            required.append(name)
    payload: dict[str, Any] = {
        "title": title,
        "type": "object",
        "properties": properties,
    }
    if required:
        payload["required"] = required
    if spec.description:
        payload["description"] = spec.description
    return payload


def _field_to_json_schema(spec: FieldSpec) -> dict[str, Any]:
    if spec.type == "enum":
        return {"type": "string", "enum": list(spec.choices or ())}
    if spec.type == "record" and spec.record is not None:
        return _record_to_json_schema(spec.record, title=spec.description)
    if spec.type == "list" and spec.items is not None:
        return {"type": "array", "items": _field_to_json_schema(spec.items)}
    mapping = {
        "string": "string",
        "number": "number",
        "date": "string",
        "bool": "boolean",
    }
    return {"type": mapping.get(spec.type, "string")}


__all__ = [
    "AttributeSchema",
    "AttributeSpec",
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
    "attributes",
    "entities",
    "field",
    "normalize_schema",
    "record",
    "relation",
    "relations",
    "records",
    "schema",
]
