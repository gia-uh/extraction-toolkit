"""Entity extraction frontend."""

from __future__ import annotations

from collections.abc import Mapping

from ..adapters.base import Adapter
from ..engine import OnnxEngine
from ..errors import AdapterNotImplementedError
from ..results import Entity


def run(
    adapter: Adapter,
    engine: OnnxEngine | None,
    text: str,
    labels: Mapping[str, str],
    *,
    threshold: float,
) -> tuple[Entity, ...]:
    method = getattr(adapter, "extract_entities", None)
    if not callable(method):
        raise AdapterNotImplementedError(
            f"adapter {adapter.name!r} does not implement entity extraction"
        )
    return tuple(method(engine, text, labels, threshold=threshold))


__all__ = ["run"]
