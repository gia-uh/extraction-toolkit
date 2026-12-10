"""Deterministic adapter used by the fast test suite and the scaffold examples.

It is intentionally not a model: it exercises the adapter contracts, schema
passing, joint extraction, records, attributes and result normalization without
downloading anything.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from ..catalog import Capabilities
from ..engine import OnnxEngine
from ..options import ExtractionOptions
from ..results import Attribute, Entity, Record, Relation, TaskResult, Usage
from ..schema import (
    AttributeSchema,
    ExtractionSchema,
    FieldSpec,
    RecordSchema,
    RelationSpec,
)
from .base import first_span


class FakeAdapter:
    """Build plausible results from the schema itself."""

    name = "fake"

    def __init__(
        self,
        *,
        capabilities: Capabilities | None = None,
        error: Exception | None = None,
        warnings: tuple[str, ...] = (),
        truncated: bool = False,
    ) -> None:
        self.capabilities = capabilities or Capabilities(
            tasks=frozenset({"entities", "relations", "records", "attributes"}),
            architectures=frozenset({"fake"}),
            record_modes=frozenset({"fields"}),
            relation_input="joint",
            modalities=frozenset({"text"}),
            languages=("en",),
            batch=True,
        )
        self._error = error
        self._warnings = tuple(warnings)
        self._truncated = bool(truncated)
        self.calls: list[dict[str, Any]] = []

    def _check(self) -> None:
        if self._error is not None:
            raise self._error

    def _result(self, **kwargs: Any) -> TaskResult:
        text = str(kwargs.pop("text", ""))
        return TaskResult(
            **kwargs,
            warnings=self._warnings,
            truncated=self._truncated,
            usage=Usage(input_tokens=len(text.split()), estimated=True),
        )

    # ------------------------------------------------------------------ joint
    def extract(
        self,
        engine: OnnxEngine | None,
        text: str,
        schema: ExtractionSchema,
        *,
        options: ExtractionOptions,
    ) -> TaskResult:
        self._check()
        self.calls.append({"task": "schema", "text": text, "schema": schema, "options": options})
        result = TaskResult()
        if schema.entities is not None:
            result = result.merge(self.extract_entities(engine, text, schema.entities.labels, options=options))
        if schema.relations is not None:
            result = result.merge(
                self.extract_relations(
                    engine,
                    text,
                    schema.relations.relations,
                    result.entities,
                    options=options,
                )
            )
        if schema.records is not None:
            mode = next(iter(self.capabilities.record_modes), "fields")
            result = result.merge(
                self.extract_records(engine, text, schema.records, mode=mode, options=options)
            )
        if schema.attributes is not None:
            result = result.merge(
                self.extract_attributes(engine, text, schema.attributes, result.entities, options=options)
            )
        return result

    # ------------------------------------------------------------- task methods
    def extract_entities(
        self,
        engine: OnnxEngine | None,
        text: str,
        labels: Mapping[str, str],
        *,
        options: ExtractionOptions,
    ) -> TaskResult:
        self._check()
        self.calls.append({"task": "entities", "text": text, "labels": dict(labels)})
        entities: list[Entity] = []
        words = _words(text)
        capitalized = [word for word in words if word[:1].isupper()]
        for index, label in enumerate(labels):
            lowered = label.lower()
            if lowered in {"person", "name"} and words:
                candidate = capitalized[0] if capitalized else words[0]
            elif lowered in {"org", "company", "organization"} and words:
                candidate = capitalized[-1] if capitalized else words[-1]
            else:
                candidate = words[index] if index < len(words) else label
            value, start, end = first_span(text, candidate, fallback=label)
            entities.append(
                Entity(
                    text=value,
                    label=label,
                    start=start,
                    end=end,
                    score=max(0.0, min(1.0, 0.9 - index * 0.1)),
                )
            )
        return self._result(entities=tuple(entities), text=text)

    def extract_relations(
        self,
        engine: OnnxEngine | None,
        text: str,
        relations: Mapping[str, RelationSpec],
        entities: tuple[Entity, ...],
        *,
        options: ExtractionOptions,
    ) -> TaskResult:
        self._check()
        self.calls.append({"task": "relations", "text": text, "relations": dict(relations)})
        by_label: dict[str, Entity] = {}
        for entity in entities:
            by_label.setdefault(entity.label, entity)
        result: list[Relation] = []
        for label, spec in relations.items():
            head = by_label.get(spec.head)
            tail = by_label.get(spec.tail)
            if head is None:
                value, start, end = first_span(text, spec.head)
                head = Entity(text=value, label=spec.head or "entity", start=start, end=end, score=0.8)
            if tail is None:
                value, start, end = first_span(text, spec.tail)
                tail = Entity(text=value, label=spec.tail or "entity", start=start, end=end, score=0.8)
            result.append(Relation(head=head, tail=tail, label=label, score=0.8))
        return self._result(relations=tuple(result), text=text)

    def extract_records(
        self,
        engine: OnnxEngine | None,
        text: str,
        schema: RecordSchema,
        *,
        mode: str,
        options: ExtractionOptions,
    ) -> TaskResult:
        self._check()
        self.calls.append({"task": "records", "text": text, "schema": schema, "mode": mode})
        records: list[Record] = []
        for record_type, spec in schema.records.items():
            fields: dict[str, Any] = {}
            evidence: dict[str, tuple[Entity, ...]] = {}
            for name, field_spec in spec.fields.items():
                value = _fake_value(name, field_spec, text)
                fields[name] = value
                if isinstance(value, str) and value in text:
                    start = text.find(value)
                    evidence[name] = (
                        Entity(text=value, label=name, start=start, end=start + len(value), score=0.7),
                    )
            records.append(Record(type=record_type, fields=fields, evidence=evidence, score=0.8))
        return self._result(records=tuple(records), text=text)

    def extract_attributes(
        self,
        engine: OnnxEngine | None,
        text: str,
        schema: AttributeSchema,
        entities: tuple[Entity, ...],
        *,
        options: ExtractionOptions,
    ) -> TaskResult:
        self._check()
        self.calls.append({"task": "attributes", "text": text, "schema": schema})
        attributes: list[Attribute] = []
        for entity in entities:
            for label, spec in schema.attributes.items():
                if spec.applies_to and entity.label not in spec.applies_to:
                    continue
                value = spec.choices[0] if spec.choices else "neutral"
                attributes.append(Attribute(label=label, value=value, entity=entity, score=0.7))
        return self._result(attributes=tuple(attributes), text=text)


def _words(text: str) -> list[str]:
    words = [word.strip(".,;:!?()[]{}") for word in text.split()]
    return [word for word in words if word and "@" not in word]


def _fake_value(name: str, spec: FieldSpec, text: str) -> Any:
    if spec.type == "bool":
        return True
    if spec.type == "number":
        return 1
    if spec.type == "date":
        return "2026-01-01"
    if spec.type == "enum":
        return spec.choices[0] if spec.choices else name
    if spec.type == "record":
        return {}
    if spec.type == "list":
        return []
    lowered = name.lower()
    if lowered in {"email", "e-mail"}:
        match = re.search(r"[\w.+-]+@[\w.-]+\.\w+", text)
        return match.group(0) if match else f"{name}@example.com"
    words = _words(text)
    capitalized = [word for word in words if word[:1].isupper()]
    if lowered in {"name", "person"} and words:
        return capitalized[0] if capitalized else words[0]
    if lowered in {"company", "org", "organization"} and words:
        return capitalized[-1] if capitalized else words[-1]
    return name


__all__ = ["FakeAdapter"]
