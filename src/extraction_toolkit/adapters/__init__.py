"""Adapter registry.

Adapters are written only when a real ONNX export demands them and are named
after the contract they implement. Third-party adapters can be registered
in-process or discovered through the ``extraction_toolkit.adapters`` entry-point
group.
"""

from __future__ import annotations

import logging
from typing import Any

from ..errors import AdapterNotAvailableError, AdapterNotImplementedError
from .base import Adapter
from .fake import FakeAdapter

logger = logging.getLogger(__name__)

ADAPTERS: dict[str, Any] = {
    "fake": FakeAdapter,
}

_REQUIRED_ROLES: dict[str, frozenset[str]] = {
    "fake": frozenset(),
}

_ENTRY_POINTS_LOADED = False


def register_adapter(name: str, factory: Any, *, replace: bool = False) -> None:
    """Register an adapter factory under ``name``."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("adapter name must be a non-empty string")
    if not callable(factory):
        raise TypeError(f"adapter factory for {name!r} must be callable")
    if name in ADAPTERS and not replace:
        raise AdapterNotAvailableError(
            f"adapter {name!r} is already registered; pass replace=True to override it"
        )
    ADAPTERS[name] = factory


def unregister_adapter(name: str) -> None:
    """Remove a registered adapter (mostly useful in tests)."""
    ADAPTERS.pop(name, None)


def _load_entry_points() -> None:
    global _ENTRY_POINTS_LOADED
    if _ENTRY_POINTS_LOADED:
        return
    _ENTRY_POINTS_LOADED = True
    try:
        from importlib.metadata import entry_points
    except ImportError:  # pragma: no cover
        return
    try:
        discovered = entry_points(group="extraction_toolkit.adapters")
    except Exception:  # noqa: BLE001 - a bad metadata backend must not break imports
        return
    for entry_point in discovered:
        try:
            register_adapter(entry_point.name, entry_point.load())
        except Exception as error:  # noqa: BLE001 - a bad plugin must not break the toolkit
            logger.warning("could not load adapter entry point %s: %s", entry_point.name, error)


def create_adapter(name: str, **options: Any) -> Adapter:
    """Instantiate adapter ``name``."""
    _load_entry_points()
    adapter_type = ADAPTERS.get(name)
    if adapter_type is None:
        raise AdapterNotImplementedError(
            f"adapter {name!r} is not implemented yet; it is written when its real ONNX "
            "export is inspected (no speculative adapters)"
        )
    return adapter_type(**options)


def required_roles(name: str, files: Any = None) -> frozenset[str]:
    """The file roles an adapter needs, for early custom-model validation."""
    factory = ADAPTERS.get(name)
    declared = getattr(factory, "required_roles", None)
    if declared is not None:
        return frozenset(str(role) for role in declared)
    return _REQUIRED_ROLES.get(name, frozenset())


def validate_adapter_files(name: str, files: Any) -> None:
    """Validate a role -> path mapping against the adapter's contract."""
    if not isinstance(files, dict) or not files:
        raise AdapterNotAvailableError(
            f"adapter {name!r} needs a role -> path mapping (files=...)"
        )
    for role, path in files.items():
        if not isinstance(role, str) or not role.strip():
            raise AdapterNotAvailableError(f"adapter {name!r}: file roles must be non-empty strings")
        if not isinstance(path, str) or not path.strip():
            raise AdapterNotAvailableError(f"adapter {name!r}: file path for {role!r} is empty")

    missing = required_roles(name, files) - set(files)
    if missing:
        raise AdapterNotAvailableError(
            f"adapter {name!r} needs file roles {sorted(missing)}; got {sorted(files)}"
        )


__all__ = [
    "ADAPTERS",
    "Adapter",
    "FakeAdapter",
    "create_adapter",
    "register_adapter",
    "required_roles",
    "unregister_adapter",
    "validate_adapter_files",
]
