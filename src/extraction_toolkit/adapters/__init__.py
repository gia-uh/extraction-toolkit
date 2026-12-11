"""Adapter registry.

Adapters are written only when a real ONNX export demands them and are named
after the contract they implement. Third-party adapters can be registered
in-process or discovered through the ``extraction_toolkit.adapters`` entry-point
group.
"""

from __future__ import annotations

import logging
from typing import Any

from ..catalog import Capabilities
from ..errors import (
    AdapterContractError,
    AdapterNotAvailableError,
    AdapterNotImplementedError,
)
from .base import (
    Adapter,
    AttributeExtractor,
    EntityExtractor,
    RecordExtractor,
    RelationExtractor,
    SchemaExtractor,
)
from .fake import FakeAdapter

logger = logging.getLogger(__name__)

ADAPTERS: dict[str, Any] = {
    "fake": FakeAdapter,
}

#: Heavy adapters are imported only when a real model selects them, so the core
#: package does not require numpy/onnxruntime just to import the toolkit.
_LAZY_ADAPTERS: dict[str, tuple[str, str]] = {
    "gliner25_boundary": ("gliner25_boundary", "Gliner25BoundaryAdapter"),
    "gliner_span": ("gliner_span", "GlinerSpanAdapter"),
    "gliner2_span": ("gliner2_span", "Gliner2SpanAdapter"),
    "nuner_zero": ("gliner_span", "NunerZeroAdapter"),
    "gliner_biomed": ("gliner_span", "BiomedGlinerSpanAdapter"),
    "gliner_pii": ("gliner_span", "PIIGlinerSpanAdapter"),
    "gliner_relex": ("gliner_relex", "GlinerRelexAdapter"),
}

_REQUIRED_ROLES: dict[str, frozenset[str]] = {
    "fake": frozenset(),
    "gliner25_boundary": frozenset({"encoder", "boundary", "tokenizer"}),
    "gliner_span": frozenset({"model", "tokenizer", "gliner_config"}),
    "gliner2_span": frozenset({"model", "tokenizer"}),
    "nuner_zero": frozenset({"model", "tokenizer", "gliner_config"}),
    "gliner_biomed": frozenset({"model", "tokenizer", "gliner_config"}),
    "gliner_pii": frozenset({"model", "tokenizer", "gliner_config"}),
    "gliner_relex": frozenset({"model", "tokenizer", "gliner_config"}),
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


def _load_lazy(name: str) -> Any | None:
    target = _LAZY_ADAPTERS.get(name)
    if target is None:
        return None
    module_name, class_name = target
    from importlib import import_module

    module = import_module(f".{module_name}", __package__)
    adapter_type = getattr(module, class_name)
    ADAPTERS[name] = adapter_type
    return adapter_type


def create_adapter(name: str, **options: Any) -> Adapter:
    """Instantiate adapter ``name`` (lazily importing heavy adapters)."""
    _load_entry_points()
    adapter_type = ADAPTERS.get(name) or _load_lazy(name)
    if adapter_type is None:
        raise AdapterNotImplementedError(
            f"adapter {name!r} is not implemented yet; it is written when its real ONNX "
            "export is inspected (no speculative adapters)"
        )
    return adapter_type(**options)


def validate_adapter_contract(adapter: Adapter) -> None:
    """Fail fast when declared tasks are not backed by a protocol."""
    capabilities = getattr(adapter, "capabilities", None)
    if not isinstance(capabilities, Capabilities):
        raise AdapterContractError(
            f"adapter {getattr(adapter, 'name', type(adapter).__name__)!r} "
            "does not declare Capabilities"
        )
    if isinstance(adapter, SchemaExtractor):
        return
    protocols = {
        "entities": EntityExtractor,
        "relations": RelationExtractor,
        "records": RecordExtractor,
        "attributes": AttributeExtractor,
    }
    missing = [
        task
        for task in capabilities.tasks
        if task in protocols and not isinstance(adapter, protocols[task])
    ]
    if missing:
        raise AdapterContractError(
            f"adapter {getattr(adapter, 'name', type(adapter).__name__)!r} declares "
            f"{sorted(missing)} but does not implement the matching protocol(s)"
        )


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
    "AttributeExtractor",
    "EntityExtractor",
    "RecordExtractor",
    "RelationExtractor",
    "SchemaExtractor",
    "register_adapter",
    "required_roles",
    "unregister_adapter",
    "validate_adapter_contract",
    "validate_adapter_files",
]
