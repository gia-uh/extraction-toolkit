"""Structured events and request correlation."""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

_request_id: ContextVar[str | None] = ContextVar("extraction_toolkit_request_id", default=None)


class JsonLogFormatter(logging.Formatter):
    """One JSON object per line, with the active request id when present."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        request_id = get_request_id()
        if request_id is not None:
            payload["request_id"] = request_id
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def new_request_id() -> str:
    return f"req_{uuid.uuid4().hex[:16]}"


def get_request_id() -> str | None:
    return _request_id.get()


def ensure_request_id(request_id: str | None = None) -> str:
    """Return the supplied id, the active one, or a new one (and activate it)."""
    value = request_id or get_request_id() or new_request_id()
    if get_request_id() != value:
        _request_id.set(value)
    return value


@contextmanager
def request_context(request_id: str | None = None) -> Iterator[str]:
    """Bind a request id for the duration of a block."""
    value = request_id or get_request_id() or new_request_id()
    token = _request_id.set(value)
    try:
        yield value
    finally:
        _request_id.reset(token)


def log_event(
    logger: logging.Logger,
    event: str,
    *,
    level: int = logging.INFO,
    **fields: Any,
) -> None:
    """Emit one structured event without ever breaking the caller."""
    payload = {"event": event, **fields}
    try:
        logger.log(level, "%s", json.dumps(payload, ensure_ascii=False, default=str))
    except Exception:  # noqa: BLE001 - logging must not break inference
        logger.log(level, "%s", payload)


def configure_logging(level: str | int = "INFO", fmt: str = "text") -> None:
    """Configure the root logger for the CLI/server."""
    handler = logging.StreamHandler()
    if fmt == "json":
        handler.setFormatter(JsonLogFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)


__all__ = [
    "JsonLogFormatter",
    "configure_logging",
    "ensure_request_id",
    "get_request_id",
    "log_event",
    "new_request_id",
    "request_context",
]
