"""Model runtime: resolve an export, load its sessions and adapter, close it."""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from .adapters import (
    Adapter,
    create_adapter,
    validate_adapter_contract,
    validate_adapter_files,
)
from .catalog import Capabilities, ModelInfo, parse_alias
from .catalog import get as get_catalog_model
from .engine import OnnxEngine
from .errors import AdapterNotAvailableError, ModelNotDownloadedError
from .models import ModelStore, ResolvedExport
from .observability import log_event

logger = logging.getLogger(__name__)


class ModelRuntime:
    """Resolve, load, warm up and close one model export."""

    def __init__(
        self,
        identifier: str | None = None,
        *,
        adapter: Adapter | str | None = None,
        adapter_options: Mapping[str, Any] | None = None,
        variant: str | None = None,
        files: Mapping[str, str] | None = None,
        home: str | Path | None = None,
        threads: int = 4,
    ) -> None:
        self._identifier = identifier
        self._store = ModelStore(home=home)
        self._variant = variant
        self._files_override = dict(files or {})
        self._injected_adapter: Adapter | None = (
            adapter if adapter is not None and not isinstance(adapter, str) else None
        )
        self._adapter: Adapter | None = None
        self._adapter_name: str | None = adapter if isinstance(adapter, str) else None
        self._adapter_options = dict(adapter_options or {})
        self._threads = int(threads)
        self._resolved: ResolvedExport | None = None
        self._engine: OnnxEngine | None = None
        self._lock = threading.RLock()

        if self._injected_adapter is not None:
            validate_adapter_contract(self._injected_adapter)

    @property
    def identifier(self) -> str:
        return self._identifier or self._store.current() or "(none)"

    @property
    def variant(self) -> str | None:
        if self._resolved is not None and self._resolved.variant is not None:
            return self._resolved.variant.name
        if self._variant is not None:
            return self._variant
        if self._identifier is not None:
            _, alias_variant = parse_alias(self._identifier)
            if alias_variant is not None:
                return alias_variant
        if self._identifier is None or self._identifier == self._store.current():
            selected = self._store.current_variant()
            if selected is not None:
                return selected
        model = get_catalog_model(self._identifier or self._store.current() or "")
        if model is not None and model.default_variant is not None:
            return model.default_variant.name
        return None

    @property
    def adapter_name(self) -> str:
        if self._injected_adapter is not None:
            return getattr(self._injected_adapter, "name", type(self._injected_adapter).__name__)
        if self._adapter_name:
            return self._adapter_name
        resolved = self._resolve()
        if resolved.contract:
            return resolved.contract
        if resolved.adapter:
            return resolved.adapter
        raise AdapterNotAvailableError(
            f"cannot infer an adapter for {self.identifier!r}; pass adapter=<name>"
        )

    @property
    def resolved(self) -> ResolvedExport:
        return self._resolve()

    @property
    def is_loaded(self) -> bool:
        return self._adapter is not None

    @property
    def capabilities(self) -> Capabilities:
        adapter = self._injected_adapter or self._adapter
        if adapter is not None:
            declared = getattr(adapter, "capabilities", None)
            if isinstance(declared, Capabilities):
                return declared
        resolved = self._resolve()
        if resolved.capabilities is not None:
            return resolved.capabilities
        if resolved.catalog is not None:
            return resolved.catalog.capabilities_for(resolved.variant)
        return Capabilities()

    def model_info(self) -> ModelInfo:
        try:
            resolved = self._resolve()
        except Exception:  # noqa: BLE001 - metadata should never hide a model error
            resolved = None
        if resolved is not None and resolved.catalog is not None:
            return resolved.catalog.info
        contract = (
            resolved.contract
            if resolved is not None and resolved.contract
            else self._safe_adapter_name() or "custom"
        )
        return ModelInfo(
            id=self.identifier,
            name=self.identifier,
            contract=contract,
            license="custom",
            params="",
            architecture="custom ONNX",
            languages="unknown",
            status="custom",
            capabilities=self.capabilities,
        )

    def _safe_adapter_name(self) -> str | None:
        try:
            return self.adapter_name
        except Exception:  # noqa: BLE001 - diagnostics must be side-effect free
            if self._injected_adapter is not None:
                return getattr(self._injected_adapter, "name", type(self._injected_adapter).__name__)
            return self._adapter_name

    def _resolve(self) -> ResolvedExport:
        with self._lock:
            if self._resolved is None:
                variant = self._variant
                if self._identifier is None and variant is None:
                    variant = self._store.current_variant()
                self._resolved = self._store.resolve(self._identifier, variant)
            return self._resolved

    def ensure(self) -> tuple[OnnxEngine | None, Adapter]:
        with self._lock:
            if self._adapter is not None:
                return self._engine, self._adapter

            if self._injected_adapter is not None:
                adapter = self._injected_adapter
                if self._engine is None and self._identifier is not None and self._files_override:
                    resolved = self._resolve()
                    if resolved.path is not None:
                        name = self._adapter_name or getattr(adapter, "name", "custom")
                        validate_adapter_files(name, self._files_override)
                        self._engine = OnnxEngine(
                            resolved.path, self._files_override, threads=self._threads
                        )
                self._adapter = adapter
                log_event(
                    logger,
                    "model.load",
                    model=self.identifier,
                    variant=self.variant,
                    adapter=getattr(adapter, "name", type(adapter).__name__),
                    origin="injected",
                )
                return self._engine, self._adapter

            resolved = self._resolve()
            name = self._adapter_name or resolved.adapter or resolved.contract
            if name is None:
                raise AdapterNotAvailableError(
                    f"cannot infer an adapter for {self.identifier!r}; pass adapter=<name>"
                )
            files = self._files_override or dict(resolved.files)
            if resolved.path is None:
                if resolved.origin == "catalog":
                    variant = resolved.variant
                    hint = f"xtk models download {resolved.identifier}"
                    if variant is not None:
                        hint += f" --variant {variant.name}"
                    raise ModelNotDownloadedError(
                        f"{resolved.identifier!r} is not downloaded yet; run `{hint}`"
                    )
                raise AdapterNotAvailableError(
                    "custom ONNX models need a local directory plus adapter and files="
                )
            if not files:
                raise AdapterNotAvailableError(
                    "the model does not declare its files; pass files={'encoder': ...}"
                )
            validate_adapter_files(name, files)

            if self._engine is None:
                self._engine = OnnxEngine(resolved.path, files, threads=self._threads)
            try:
                self._adapter = create_adapter(name, **self._adapter_options)
                validate_adapter_contract(self._adapter)
            except Exception:
                if self._engine is not None:
                    self._engine.close()
                    self._engine = None
                raise
            log_event(
                logger,
                "model.load",
                model=self.identifier,
                variant=self.variant,
                adapter=name,
                origin=resolved.origin,
            )
            return self._engine, self._adapter

    def warmup(self) -> ModelRuntime:
        with self._lock:
            engine, adapter = self.ensure()
            warmup = getattr(adapter, "warmup", None)
            if callable(warmup):
                warmup(engine)
        log_event(
            logger,
            "model.warmup",
            model=self.identifier,
            variant=self.variant,
            adapter=self.adapter_name,
        )
        return self

    def close(self) -> None:
        with self._lock:
            if self._engine is not None:
                self._engine.close()
                self._engine = None
            self._adapter = None
        log_event(logger, "model.close", model=self.identifier, variant=self.variant)

    @contextmanager
    def inference_lock(self) -> Iterator[None]:
        with self._lock:
            yield

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


__all__ = ["ModelRuntime"]
