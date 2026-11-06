"""Relation extraction frontend."""

from __future__ import annotations

from collections.abc import Mapping

from ..adapters.base import Adapter
from ..engine import OnnxEngine
from ..errors import AdapterNotImplementedError
from ..results import Entity, Relation
from ..schema import RelationSpec


def run(
    adapter: Adapter,
    engine: OnnxEngine | None,
    text: str,
    relations: Mapping[str, RelationSpec],
    entities: tuple[Entity, ...],
    *,
    threshold: float,
) -> tuple[Relation, ...]:
    method = getattr(adapter, "extract_relations", None)
    if not callable(method):
        raise AdapterNotImplementedError(
            f"adapter {adapter.name!r} does not implement relation extraction"
        )
    return tuple(method(engine, text, relations, entities, threshold=threshold))


__all__ = ["run"]
