"""Planned adapter for the GLiNER 2 span-rep contract.

This module is a scaffold. It will be implemented when the corresponding ONNX
export passes the verification gate.
"""

from __future__ import annotations

from typing import Any

from ..errors import AdapterNotImplementedError


class Gliner2SpanAdapter:
    """Planned GLiNER 2 span-rep adapter."""

    name = "gliner2_span"

    def __init__(self, **options: Any) -> None:
        self.options = dict(options)

    def _not_ready(self) -> None:
        raise AdapterNotImplementedError(
            "adapter 'gliner2_span' is planned but not implemented; verify its ONNX export first"
        )

    def extract_entities(self, *args: Any, **kwargs: Any) -> Any:
        self._not_ready()

    def extract_relations(self, *args: Any, **kwargs: Any) -> Any:
        self._not_ready()

    def extract_records(self, *args: Any, **kwargs: Any) -> Any:
        self._not_ready()


__all__ = ["Gliner2SpanAdapter"]
