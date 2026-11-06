"""GLiNER 2.5 ``fields`` decoder (planned).

The schema fields become ``[E]`` queries; the boundary graph returns spans; this
module will group spans into records using the anchor and cardinality.
"""

from __future__ import annotations

from typing import Any

from ..errors import AdapterNotImplementedError


def assemble_records(*args: Any, **kwargs: Any) -> Any:
    """Assemble records from per-field spans (F2)."""
    raise AdapterNotImplementedError(
        "the GLiNER 2.5 fields decoder is planned for F2; verify its ONNX export first"
    )


__all__ = ["assemble_records"]
