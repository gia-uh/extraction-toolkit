"""GLiFormer ``head`` decoder (planned).

The graph exposes ``structuring`` outputs (``membership``, ``objectness`` and
``anchor_mask``); this module will translate them into ``Record`` instances.
"""

from __future__ import annotations

from typing import Any

from ..errors import AdapterNotImplementedError


def decode_structuring(*args: Any, **kwargs: Any) -> Any:
    """Decode the structuring head into records (F2)."""
    raise AdapterNotImplementedError(
        "the GLiFormer structuring decoder is planned for F2; verify its ONNX export first"
    )


__all__ = ["decode_structuring"]
