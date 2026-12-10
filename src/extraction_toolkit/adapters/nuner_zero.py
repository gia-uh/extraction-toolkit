"""NuNER Zero re-export.

The ONNX export is a fused GLiNER marker/span graph, so the implementation lives
in :mod:`extraction_toolkit.adapters.gliner_span`.
"""

from __future__ import annotations

from .gliner_span import NunerZeroAdapter

__all__ = ["NunerZeroAdapter"]
