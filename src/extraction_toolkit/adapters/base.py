"""Adapter contracts.

An adapter owns a model's usage contract: prompts, tensors and decoding. The
base ``Adapter`` only declares identity and capabilities; task support is
expressed through the optional protocols below. A model that handles several
tasks in one pass implements ``SchemaExtractor`` and the facade calls it once.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, runtime_checkable

from ..catalog import Capabilities
from ..engine import OnnxEngine
from ..options import ExtractionOptions
from ..results import Entity, TaskResult
from ..schema import AttributeSchema, ExtractionSchema, RecordSchema, RelationSpec


class Adapter(Protocol):
    """Every adapter has a name and an export capability descriptor."""

    name: str
    capabilities: Capabilities


@runtime_checkable
class SchemaExtractor(Protocol):
    """The primary contract for joint/multi-task models."""

    def extract(
        self,
        engine: OnnxEngine | None,
        text: str,
        schema: ExtractionSchema,
        *,
        options: ExtractionOptions,
    ) -> TaskResult: ...


@runtime_checkable
class EntityExtractor(Protocol):
    def extract_entities(
        self,
        engine: OnnxEngine | None,
        text: str,
        labels: Mapping[str, str],
        *,
        options: ExtractionOptions,
    ) -> TaskResult: ...


@runtime_checkable
class RelationExtractor(Protocol):
    def extract_relations(
        self,
        engine: OnnxEngine | None,
        text: str,
        relations: Mapping[str, RelationSpec],
        entities: tuple[Entity, ...],
        *,
        options: ExtractionOptions,
    ) -> TaskResult: ...


@runtime_checkable
class RecordExtractor(Protocol):
    def extract_records(
        self,
        engine: OnnxEngine | None,
        text: str,
        schema: RecordSchema,
        *,
        mode: str,
        options: ExtractionOptions,
    ) -> TaskResult: ...


@runtime_checkable
class AttributeExtractor(Protocol):
    def extract_attributes(
        self,
        engine: OnnxEngine | None,
        text: str,
        schema: AttributeSchema,
        entities: tuple[Entity, ...],
        *,
        options: ExtractionOptions,
    ) -> TaskResult: ...


def first_span(text: str, needle: str, *, fallback: str | None = None) -> tuple[str, int, int]:
    """Return ``(text, start, end)`` for a needle, falling back to the first word."""
    value = needle if needle and needle in text else ""
    if not value:
        words = text.strip().split()
        value = fallback or (words[0] if words else needle)
    start = text.find(value)
    if start < 0:
        start = 0
    return value, start, start + len(value)


__all__ = [
    "Adapter",
    "AttributeExtractor",
    "EntityExtractor",
    "RecordExtractor",
    "RelationExtractor",
    "SchemaExtractor",
    "first_span",
]
