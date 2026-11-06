"""Adapter contract and shared helpers.

An adapter is the only place that knows a model's usage contract: how to build
its prompt, which tensors to feed and how to decode its output. Adding a model
that shares a contract is a catalog variant, not a new adapter.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, runtime_checkable

from ..catalog import Capabilities
from ..engine import OnnxEngine
from ..results import Entity, Record, Relation
from ..schema import RecordSchema, RelationSpec


@runtime_checkable
class Adapter(Protocol):
    """What :class:`~extraction_toolkit.extractor.Extractor` needs."""

    name: str
    capabilities: Capabilities

    def extract_entities(
        self,
        engine: OnnxEngine | None,
        text: str,
        labels: Mapping[str, str],
        *,
        threshold: float,
    ) -> tuple[Entity, ...]: ...

    def extract_relations(
        self,
        engine: OnnxEngine | None,
        text: str,
        relations: Mapping[str, RelationSpec],
        entities: tuple[Entity, ...],
        *,
        threshold: float,
    ) -> tuple[Relation, ...]: ...

    def extract_records(
        self,
        engine: OnnxEngine | None,
        text: str,
        schema: RecordSchema,
        *,
        mode: str,
        threshold: float,
    ) -> tuple[Record, ...]: ...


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


__all__ = ["Adapter", "first_span"]
