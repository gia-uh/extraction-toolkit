"""Typed extraction results.

Adapters return :class:`TaskResult`; the facade adds model identity, latency and
request metadata to produce :class:`Extraction`. Offsets are half-open code-point
offsets over the original text.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field as dc_field
from typing import Any, Literal


@dataclass(frozen=True)
class Usage:
    """Token accounting for one extraction."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated: bool = False

    def __post_init__(self) -> None:
        for name in ("input_tokens", "output_tokens", "total_tokens"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
        if self.total_tokens == 0:
            object.__setattr__(self, "total_tokens", self.input_tokens + self.output_tokens)

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "estimated": self.estimated,
        }


@dataclass(frozen=True)
class Entity:
    """One entity span over the original text."""

    text: str
    label: str
    start: int
    end: int
    score: float
    score_kind: str = "sigmoid"

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise ValueError("Entity.text must be a string")
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError("Entity.label must be a non-empty string")
        if not isinstance(self.start, int) or not isinstance(self.end, int):
            raise ValueError("Entity offsets must be integers")
        if self.start < 0 or self.end < self.start:
            raise ValueError(f"invalid entity offsets: {self.start}:{self.end}")

    @property
    def length(self) -> int:
        return self.end - self.start

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "label": self.label,
            "start": self.start,
            "end": self.end,
            "score": float(self.score),
            "score_kind": self.score_kind,
        }


@dataclass(frozen=True)
class Relation:
    """A directed relation between two entity spans."""

    head: Entity
    tail: Entity
    label: str
    score: float

    def __post_init__(self) -> None:
        if not isinstance(self.head, Entity) or not isinstance(self.tail, Entity):
            raise ValueError("Relation head and tail must be Entity instances")
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError("Relation.label must be a non-empty string")

    def to_dict(self) -> dict[str, Any]:
        return {
            "head": self.head.to_dict(),
            "tail": self.tail.to_dict(),
            "label": self.label,
            "score": float(self.score),
        }


@dataclass(frozen=True)
class Record:
    """One instance of a caller-defined record schema."""

    type: str
    fields: Mapping[str, Any]
    evidence: Mapping[str, tuple[Entity, ...]] = dc_field(default_factory=dict)
    score: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.type, str) or not self.type.strip():
            raise ValueError("Record.type must be a non-empty string")
        if not isinstance(self.fields, Mapping):
            raise ValueError("Record.fields must be a mapping")
        object.__setattr__(self, "fields", dict(self.fields))
        object.__setattr__(
            self,
            "evidence",
            {str(key): tuple(value) for key, value in dict(self.evidence).items()},
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "fields": dict(self.fields),
            "evidence": {
                key: [entity.to_dict() for entity in value]
                for key, value in self.evidence.items()
            },
            "score": self.score,
        }


@dataclass(frozen=True)
class Attribute:
    """A span-level attribute such as sentiment attached to an entity."""

    label: str
    value: Any
    entity: Entity | None = None
    score: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError("Attribute.label must be a non-empty string")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"label": self.label, "value": self.value}
        if self.entity is not None:
            payload["entity"] = self.entity.to_dict()
        if self.score is not None:
            payload["score"] = float(self.score)
        return payload


RecordMode = Literal["fields", "head"]


@dataclass(frozen=True)
class TaskResult:
    """What one adapter handler returns before the facade adds identity metadata."""

    entities: tuple[Entity, ...] = ()
    relations: tuple[Relation, ...] = ()
    records: tuple[Record, ...] = ()
    attributes: tuple[Attribute, ...] = ()
    warnings: tuple[str, ...] = ()
    truncated: bool = False
    usage: Usage | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "entities", tuple(self.entities))
        object.__setattr__(self, "relations", tuple(self.relations))
        object.__setattr__(self, "records", tuple(self.records))
        object.__setattr__(self, "attributes", tuple(self.attributes))
        object.__setattr__(self, "warnings", tuple(str(warning) for warning in self.warnings))

    def merge(self, other: TaskResult) -> TaskResult:
        """Combine two handler results without losing warnings/usage."""
        usage = self.usage
        if other.usage is not None:
            if usage is None:
                usage = other.usage
            else:
                usage = Usage(
                    input_tokens=usage.input_tokens + other.usage.input_tokens,
                    output_tokens=usage.output_tokens + other.usage.output_tokens,
                    estimated=usage.estimated or other.usage.estimated,
                )
        return TaskResult(
            entities=self.entities + other.entities,
            relations=self.relations + other.relations,
            records=self.records + other.records,
            attributes=self.attributes + other.attributes,
            warnings=tuple(dict.fromkeys(self.warnings + other.warnings)),
            truncated=self.truncated or other.truncated,
            usage=usage,
        )


@dataclass(frozen=True)
class Extraction:
    """The canonical result of one extraction call."""

    entities: tuple[Entity, ...] = ()
    relations: tuple[Relation, ...] = ()
    records: tuple[Record, ...] = ()
    attributes: tuple[Attribute, ...] = ()
    model: str | None = None
    variant: str | None = None
    adapter: str | None = None
    record_mode: RecordMode | None = None
    usage: Usage = dc_field(default_factory=Usage)
    latency_ms: float | None = None
    warnings: tuple[str, ...] = ()
    request_id: str | None = None
    truncated: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "entities", tuple(self.entities))
        object.__setattr__(self, "relations", tuple(self.relations))
        object.__setattr__(self, "records", tuple(self.records))
        object.__setattr__(self, "attributes", tuple(self.attributes))
        object.__setattr__(self, "warnings", tuple(str(warning) for warning in self.warnings))

    def to_payload(self) -> dict[str, Any]:
        """JSON-friendly payload used by the CLI and REST surfaces."""
        return {
            "model": self.model,
            "variant": self.variant,
            "adapter": self.adapter,
            "record_mode": self.record_mode,
            "entities": [entity.to_dict() for entity in self.entities],
            "relations": [relation.to_dict() for relation in self.relations],
            "records": [record.to_dict() for record in self.records],
            "attributes": [attribute.to_dict() for attribute in self.attributes],
            "usage": self.usage.to_dict(),
            "latency_ms": self.latency_ms,
            "warnings": list(self.warnings),
            "request_id": self.request_id,
            "truncated": self.truncated,
        }

    def to_dict(self) -> dict[str, Any]:
        return self.to_payload()


__all__ = [
    "Attribute",
    "Entity",
    "Extraction",
    "Record",
    "RecordMode",
    "Relation",
    "TaskResult",
    "Usage",
]
