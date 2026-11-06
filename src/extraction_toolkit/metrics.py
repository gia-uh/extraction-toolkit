"""Small, dependency-free Prometheus text exposition.

The server owns a ``Metrics`` instance; the core stays provider-agnostic. Labels
are deliberately low-cardinality: HTTP paths are normalized to route templates
and text/schema content is never used as a label.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from collections.abc import Iterable, Mapping

_DEFAULT_BUCKETS = (
    0.001,
    0.0025,
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
)

_KNOWN_PATHS = {
    "/health",
    "/ready",
    "/v1/info",
    "/v1/models",
    "/v1/models/{id}",
    "/v1/extract",
    "/v1/extract/batch",
    "/metrics",
}


def metric_path(path: str) -> str:
    """Collapse high-cardinality paths into stable route labels."""
    if path.startswith("/v1/models/"):
        return "/v1/models/{id}"
    if path in _KNOWN_PATHS:
        return path
    if path.startswith(("/docs", "/redoc")) or path == "/openapi.json":
        return "docs"
    return "other"


def _labels_key(labels: Mapping[str, str] | None) -> tuple[tuple[str, str], ...]:
    if not labels:
        return ()
    return tuple(sorted((str(key), str(value)) for key, value in labels.items()))


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _format_labels(labels: tuple[tuple[str, str], ...], extra: tuple[tuple[str, str], ...] = ()) -> str:
    merged = dict(labels)
    merged.update(dict(extra))
    if not merged:
        return ""
    body = ",".join(f'{key}="{_escape(value)}"' for key, value in sorted(merged.items()))
    return "{" + body + "}"


class Metrics:
    """Thread-safe counters, gauges and histograms with Prometheus rendering."""

    def __init__(self, buckets: Iterable[float] = _DEFAULT_BUCKETS) -> None:
        self._lock = threading.RLock()
        self._buckets = tuple(sorted({float(value) for value in buckets}))
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = defaultdict(float)
        self._gauges: dict[tuple[str, tuple[tuple[str, str], ...]], float] = defaultdict(float)
        self._histograms: dict[tuple[str, tuple[tuple[str, str], ...]], list[float]] = {}

    def inc(self, name: str, labels: Mapping[str, str] | None = None, value: float = 1.0) -> None:
        with self._lock:
            self._counters[(name, _labels_key(labels))] += float(value)

    def add_gauge(
        self, name: str, labels: Mapping[str, str] | None = None, value: float = 1.0
    ) -> None:
        with self._lock:
            self._gauges[(name, _labels_key(labels))] += float(value)

    def set_gauge(
        self, name: str, labels: Mapping[str, str] | None = None, value: float = 0.0
    ) -> None:
        with self._lock:
            self._gauges[(name, _labels_key(labels))] = float(value)

    def observe(
        self, name: str, value: float, labels: Mapping[str, str] | None = None
    ) -> None:
        with self._lock:
            self._histograms.setdefault((name, _labels_key(labels)), []).append(float(value))

    def render(self) -> str:
        lines: list[str] = []
        with self._lock:
            for (name, labels), value in sorted(self._counters.items()):
                lines.append(f"{name}{_format_labels(labels)} {value}")
            for (name, labels), value in sorted(self._gauges.items()):
                lines.append(f"{name}{_format_labels(labels)} {value}")
            for (name, labels), values in sorted(self._histograms.items()):
                for bucket in self._buckets:
                    count = sum(1 for value in values if value <= bucket)
                    lines.append(
                        f"{name}_bucket{_format_labels(labels, (('le', str(bucket)),))} {count}"
                    )
                lines.append(
                    f"{name}_bucket{_format_labels(labels, (('le', '+Inf'),))} {len(values)}"
                )
                lines.append(f"{name}_sum{_format_labels(labels)} {sum(values)}")
                lines.append(f"{name}_count{_format_labels(labels)} {len(values)}")
        return "\n".join(lines) + ("\n" if lines else "")


__all__ = ["Metrics", "metric_path"]
