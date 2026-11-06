"""The public, library-first surface.

``Extractor`` resolves a curated model (or a custom local directory), opens the
one ONNX engine, validates the caller schema against the model capabilities and
runs the capability-specific frontends. It is the superset: the CLI and REST
surfaces only project this API.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from .adapters import Adapter, create_adapter, validate_adapter_files
from .catalog import Capabilities, ModelInfo
from .catalog import get as get_catalog_model
from .engine import OnnxEngine, encode
from .errors import (
    AdapterNotAvailableError,
    InvalidRequestError,
    ModelNotDownloadedError,
    TruncationError,
    UnsupportedCapabilityError,
)
from .models import ModelStore, ResolvedModel
from .observability import ensure_request_id, log_event, request_context
from .results import Extraction, Usage
from .schema import (
    ExtractionSchema,
    RecordSpec,
    RelationSpec,
    SchemaInput,
    normalize_schema,
)
from .schema import (
    schema as build_schema,
)
from .tasks import run_entities, run_records, run_relations

logger = logging.getLogger(__name__)


class Extractor:
    """A local ONNX extractor, loaded lazily on first use.

    Parameters
    ----------
    identifier:
        Catalog id, cached variant, local directory, or hub repo
        (``org/name``). When omitted, the model in use from ``config.json`` is
        used.
    adapter:
        Adapter name or a ready-made adapter instance (tests, custom runtimes).
    variant:
        Quantization variant (``fp16``, ``fp32``, ``int8``, ``q4``...).
    files:
        Role -> file mapping for custom local models (``encoder``, ``boundary``,
        ``tokenizer``...).
    home / threads:
        Toolkit home override and ONNX Runtime thread count.
    strict:
        When true, a truncated extraction raises ``TruncationError`` instead of
        returning a truncated result. Can be overridden per call.
    """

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
        strict: bool = False,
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
        self._strict = bool(strict)
        self._resolved: ResolvedModel | None = None
        self._engine: OnnxEngine | None = None
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ info
    @property
    def identifier(self) -> str:
        return self._identifier or self._store.current() or "(none)"

    @property
    def variant(self) -> str | None:
        if self._resolved is not None and self._resolved.variant is not None:
            return self._resolved.variant.name
        if self._variant is not None:
            return self._variant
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
        if resolved.catalog is not None:
            return resolved.catalog.contract
        if resolved.adapter:
            return resolved.adapter
        raise AdapterNotAvailableError(
            f"cannot infer an adapter for {self.identifier!r}; pass adapter=<name>"
        )

    @property
    def resolved(self) -> ResolvedModel:
        return self._resolve()

    @property
    def is_loaded(self) -> bool:
        return self._adapter is not None

    def _safe_adapter_name(self) -> str | None:
        try:
            return self.adapter_name
        except Exception:  # noqa: BLE001 - diagnostics must be side-effect free
            if self._injected_adapter is not None:
                return getattr(self._injected_adapter, "name", type(self._injected_adapter).__name__)
            return self._adapter_name

    @property
    def capabilities(self) -> Capabilities:
        adapter = self._injected_adapter or self._adapter
        if adapter is not None:
            declared = getattr(adapter, "capabilities", None)
            if isinstance(declared, Capabilities):
                return declared
            return Capabilities()
        resolved = self._resolve()
        if resolved.catalog is not None:
            return resolved.catalog.capabilities
        return Capabilities()

    def model_info(self) -> ModelInfo:
        """Typed metadata for catalog models; a minimal descriptor otherwise."""
        try:
            resolved = self._resolve()
        except Exception:  # noqa: BLE001 - metadata should never hide a model error
            resolved = None
        if resolved is not None and resolved.catalog is not None:
            return resolved.catalog.info
        return ModelInfo(
            id=self.identifier,
            name=self.identifier,
            contract=self._safe_adapter_name() or "custom",
            license="custom",
            params="",
            architecture="custom ONNX",
            languages="unknown",
            status="custom",
            capabilities=self.capabilities,
        )

    # ------------------------------------------------------------- lifecycle
    def _resolve(self) -> ResolvedModel:
        with self._lock:
            if self._resolved is None:
                variant = self._variant
                if self._identifier is None and variant is None:
                    variant = self._store.current_variant()
                self._resolved = self._store.resolve(self._identifier, variant)
            return self._resolved

    def _ensure(self) -> tuple[OnnxEngine | None, Adapter]:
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
            name = self._adapter_name or resolved.adapter
            if name is None and resolved.catalog is not None:
                name = resolved.catalog.contract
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

    def warmup(self) -> Extractor:
        """Load the adapter (and, through it, the ONNX sessions) ahead of use."""
        with self._lock:
            engine, adapter = self._ensure()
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
        """Release ONNX sessions and the loaded adapter. Idempotent."""
        with self._lock:
            if self._engine is not None:
                self._engine.close()
                self._engine = None
            self._adapter = None
        log_event(logger, "model.close", model=self.identifier, variant=self.variant)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    # ------------------------------------------------------------ extraction
    def extract(
        self,
        text: str,
        schema: SchemaInput,
        *,
        threshold: float = 0.5,
        record_mode: str | None = None,
        strict: bool | None = None,
        request_id: str | None = None,
    ) -> Extraction:
        """Extract every task described by ``schema`` in one call."""
        if not isinstance(text, str) or not text.strip():
            raise InvalidRequestError("cannot extract from an empty text")
        if not 0.0 <= float(threshold) <= 1.0:
            raise InvalidRequestError("threshold must be between 0 and 1")
        normalized = self._validate_schema(schema, record_mode)
        strict_mode = self._strict if strict is None else bool(strict)
        rid = ensure_request_id(request_id)
        started = time.perf_counter()

        with request_context(rid):
            try:
                log_event(
                    logger,
                    "extract.start",
                    request_id=rid,
                    model=self.identifier,
                    variant=self.variant,
                    adapter=self._safe_adapter_name(),
                    tasks=normalized.tasks,
                )
                with self._lock:
                    engine, adapter = self._ensure()
                    entities = (
                        run_entities(
                            adapter,
                            engine,
                            text,
                            normalized.entities.labels,  # type: ignore[union-attr]
                            threshold=float(threshold),
                        )
                        if normalized.entities is not None
                        else ()
                    )
                    relations = (
                        run_relations(
                            adapter,
                            engine,
                            text,
                            normalized.relations.relations,  # type: ignore[union-attr]
                            entities,
                            threshold=float(threshold),
                        )
                        if normalized.relations is not None
                        else ()
                    )
                    records = (
                        run_records(
                            adapter,
                            engine,
                            text,
                            normalized.records,  # type: ignore[arg-type]
                            mode=record_mode or self.capabilities.record_mode or "fields",
                            threshold=float(threshold),
                        )
                        if normalized.records is not None
                        else ()
                    )
                    usage = self._usage(engine, text)
                    latency_ms = (time.perf_counter() - started) * 1000.0
                    result = Extraction(
                        entities=entities,
                        relations=relations,
                        records=records,
                        model=self.identifier,
                        variant=self.variant,
                        adapter=self.adapter_name,
                        record_mode=(
                            record_mode or self.capabilities.record_mode
                            if normalized.records is not None
                            else None
                        ),
                        usage=usage,
                        latency_ms=latency_ms,
                        request_id=rid,
                    )
                if strict_mode and result.truncated:
                    raise TruncationError(
                        f"{self.identifier!r} truncated the input; "
                        + ("; ".join(result.warnings) if result.warnings else "no details")
                    )
                log_event(
                    logger,
                    "extract.end",
                    request_id=rid,
                    model=self.identifier,
                    variant=self.variant,
                    adapter=self._safe_adapter_name(),
                    entities=len(result.entities),
                    relations=len(result.relations),
                    records=len(result.records),
                    latency_ms=round(latency_ms, 3),
                )
                return result
            except BaseException as error:
                log_event(
                    logger,
                    "extract.error",
                    level=logging.ERROR,
                    request_id=rid,
                    model=self.identifier,
                    variant=self.variant,
                    adapter=self._safe_adapter_name(),
                    error_code=getattr(error, "code", type(error).__name__),
                    error=type(error).__name__,
                )
                raise

    def extract_entities(
        self,
        text: str,
        labels: Mapping[str, str] | Sequence[str],
        *,
        threshold: float = 0.5,
        request_id: str | None = None,
    ) -> Extraction:
        """Entity extraction convenience wrapper."""
        if isinstance(labels, Mapping):
            entity_map = {str(label): str(description) for label, description in labels.items()}
        elif isinstance(labels, Sequence) and not isinstance(labels, (str, bytes)):
            entity_map = {str(label): str(label) for label in labels}
        else:
            raise InvalidRequestError("labels must be a mapping or a sequence of labels")
        return self.extract(
            text,
            build_schema(entities=entity_map),
            threshold=threshold,
            request_id=request_id,
        )

    def extract_relations(
        self,
        text: str,
        relations: Mapping[str, RelationSpec],
        *,
        entities: Mapping[str, str] | None = None,
        threshold: float = 0.5,
        request_id: str | None = None,
    ) -> Extraction:
        """Relation extraction convenience wrapper."""
        return self.extract(
            text,
            build_schema(relations=relations, entities=entities),
            threshold=threshold,
            request_id=request_id,
        )

    def extract_records(
        self,
        text: str,
        records: Mapping[str, RecordSpec],
        *,
        mode: str | None = None,
        threshold: float = 0.5,
        request_id: str | None = None,
    ) -> Extraction:
        """Schema-first record extraction convenience wrapper."""
        return self.extract(
            text,
            build_schema(records=records),
            threshold=threshold,
            record_mode=mode,
            request_id=request_id,
        )

    def extract_many(
        self,
        texts: Iterable[str],
        schema: SchemaInput,
        *,
        threshold: float = 0.5,
        record_mode: str | None = None,
        request_id: str | None = None,
    ) -> list[Extraction]:
        """Run one schema over many texts, loading the model once."""
        if isinstance(texts, (str, bytes)):
            raise InvalidRequestError("texts must be an iterable of strings, not a string")
        rid = ensure_request_id(request_id)
        return [
            self.extract(
                text,
                schema,
                threshold=threshold,
                record_mode=record_mode,
                request_id=f"{rid}:{index}",
            )
            for index, text in enumerate(texts)
        ]

    # ---------------------------------------------------------------- async
    async def aextract(
        self,
        text: str,
        schema: SchemaInput,
        *,
        threshold: float = 0.5,
        record_mode: str | None = None,
        strict: bool | None = None,
        request_id: str | None = None,
    ) -> Extraction:
        return await asyncio.to_thread(
            self.extract,
            text,
            schema,
            threshold=threshold,
            record_mode=record_mode,
            strict=strict,
            request_id=request_id,
        )

    async def aextract_many(
        self,
        texts: Iterable[str],
        schema: SchemaInput,
        *,
        threshold: float = 0.5,
        record_mode: str | None = None,
        request_id: str | None = None,
    ) -> list[Extraction]:
        return await asyncio.to_thread(
            self.extract_many,
            texts,
            schema,
            threshold=threshold,
            record_mode=record_mode,
            request_id=request_id,
        )

    # ---------------------------------------------------------- custom models
    @classmethod
    def from_onnx(
        cls,
        path: str | Path,
        *,
        adapter: Adapter | str,
        files: Mapping[str, str] | None = None,
        **kwargs: Any,
    ) -> Extractor:
        """Open a local ONNX model with an explicit adapter and role map."""
        target = Path(path).expanduser()
        if not target.is_dir():
            raise AdapterNotAvailableError(f"custom ONNX model directory not found: {target}")
        if not files:
            raise AdapterNotAvailableError(
                "from_onnx needs files={'role': 'relative/path.onnx', ...}"
            )
        return cls(str(target), adapter=adapter, files=files, **kwargs)

    # --------------------------------------------------------------- helpers
    def _validate_schema(self, schema: SchemaInput | None, record_mode: str | None) -> ExtractionSchema:
        if schema is None:
            from .errors import SchemaRequiredError

            raise SchemaRequiredError("an extraction schema is required")
        normalized = normalize_schema(schema)
        capabilities = self.capabilities
        for task in normalized.tasks:
            if not capabilities.supports(task):
                raise UnsupportedCapabilityError(
                    f"model {self.identifier!r} does not support {task!r}; "
                    f"it supports {list(capabilities.tasks)}"
                )
        if normalized.relations is not None and not capabilities.relations:
            raise UnsupportedCapabilityError(
                f"model {self.identifier!r} does not support relation extraction"
            )
        if normalized.records is not None:
            if not capabilities.records:
                raise UnsupportedCapabilityError(
                    f"model {self.identifier!r} does not support record extraction"
                )
            model_mode = capabilities.record_mode
            if model_mode is None:
                raise UnsupportedCapabilityError(
                    f"model {self.identifier!r} has no record_mode; records cannot be decoded"
                )
            requested = record_mode or model_mode
            if requested not in {"fields", "head"}:
                from .errors import InvalidSchemaError

                raise InvalidSchemaError(
                    f"record_mode must be 'fields' or 'head', got {requested!r}"
                )
            if requested != model_mode:
                raise UnsupportedCapabilityError(
                    f"model {self.identifier!r} uses record_mode {model_mode!r}, not {requested!r}"
                )
        if normalized.entities is not None:
            if capabilities.max_labels is not None and len(normalized.entities.labels) > capabilities.max_labels:
                raise UnsupportedCapabilityError(
                    f"the schema has {len(normalized.entities.labels)} labels; "
                    f"the model supports at most {capabilities.max_labels}"
                )
            if capabilities.labels is not None:
                unsupported = set(normalized.entities.labels) - set(capabilities.labels)
                if unsupported:
                    raise UnsupportedCapabilityError(
                        f"the model has fixed labels; unsupported: {sorted(unsupported)}"
                    )
        return normalized

    @staticmethod
    def _usage(engine: OnnxEngine | None, text: str) -> Usage:
        if engine is not None:
            try:
                return Usage(
                    input_tokens=len(encode(engine.tokenizer, text)),
                    output_tokens=0,
                    estimated=True,
                )
            except Exception:  # noqa: BLE001 - usage must never break extraction
                pass
        return Usage(input_tokens=len(text.split()), output_tokens=0, estimated=True)


__all__ = ["Extractor"]
