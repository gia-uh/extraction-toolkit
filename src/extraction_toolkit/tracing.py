"""Optional OpenTelemetry tracing.

The core never imports this module. The server does when the ``[tracing]`` extra
is installed and tracing is enabled.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


def configure_tracing(enabled: bool = False) -> Any | None:
    if not enabled:
        return None
    try:
        from opentelemetry import trace
    except ImportError:
        return None
    return trace.get_tracer("extraction_toolkit")


@contextmanager
def tracing_span(tracer: Any | None, name: str, **attributes: Any) -> Iterator[Any | None]:
    if tracer is None:
        yield None
        return
    with tracer.start_as_current_span(name) as span:
        for key, value in attributes.items():
            if value is not None:
                span.set_attribute(key, value)
        yield span


__all__ = ["configure_tracing", "tracing_span"]
