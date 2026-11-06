"""Record extraction frontend.

The schema is the same for ``fields`` and ``head``; only the decoder changes.
"""

from __future__ import annotations

from ..adapters.base import Adapter
from ..engine import OnnxEngine
from ..errors import AdapterNotImplementedError
from ..results import Record
from ..schema import RecordSchema


def run(
    adapter: Adapter,
    engine: OnnxEngine | None,
    text: str,
    schema: RecordSchema,
    *,
    mode: str,
    threshold: float,
) -> tuple[Record, ...]:
    method = getattr(adapter, "extract_records", None)
    if not callable(method):
        raise AdapterNotImplementedError(
            f"adapter {adapter.name!r} does not implement record extraction"
        )
    return tuple(method(engine, text, schema, mode=mode, threshold=threshold))


__all__ = ["run"]
