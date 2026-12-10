"""The public, library-first surface."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Self

from .adapters import Adapter
from .catalog import Capabilities, ModelInfo
from .engine import OnnxEngine, encode
from .errors import (
    InvalidRequestError,
    SchemaRequiredError,
    TextTooLongError,
    TruncationError,
)
from .models import ResolvedExport
from .observability import ensure_request_id, log_event, request_context
from .options import ExtractionOptions
from .results import Extraction, Usage
from .runtime import ModelRuntime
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
from .service import ExtractionService, build_extraction

logger = logging.getLogger(__name__)


class Extractor:
    """A local ONNX extractor, loaded lazily on first use."""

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
        self._runtime = ModelRuntime(
            identifier,
            adapter=adapter,
            adapter_options=adapter_options,
            variant=variant,
            files=files,
            home=home,
            threads=threads,
        )
        self._service = ExtractionService()
        self._strict = bool(strict)

    # ------------------------------------------------------------------ info
    @property
    def identifier(self) -> str:
        return self._runtime.identifier

    @property
    def variant(self) -> str | None:
        return self._runtime.variant

    @property
    def adapter_name(self) -> str:
        return self._runtime.adapter_name

    @property
    def resolved(self) -> ResolvedExport:
        return self._runtime.resolved

    @property
    def is_loaded(self) -> bool:
        return self._runtime.is_loaded

    @property
    def capabilities(self) -> Capabilities:
        return self._runtime.capabilities

    def model_info(self) -> ModelInfo:
        return self._runtime.model_info()

    # ------------------------------------------------------------- lifecycle
    def warmup(self) -> Extractor:
        self._runtime.warmup()
        return self

    def close(self) -> None:
        self._runtime.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    # ------------------------------------------------------------ extraction
    def extract(
        self,
        text: str,
        schema: SchemaInput,
        *,
        options: ExtractionOptions | None = None,
        threshold: float = 0.5,
        record_mode: str | None = None,
        strict: bool | None = None,
        request_id: str | None = None,
    ) -> Extraction:
        """Extract every task described by ``schema`` in one call."""
        if not isinstance(text, str) or not text.strip():
            raise InvalidRequestError("cannot extract from an empty text")
        if schema is None:
            raise SchemaRequiredError("an extraction schema is required")
        normalized = normalize_schema(schema)
        strict_mode = self._strict if strict is None else bool(strict)
        resolved_options = options or ExtractionOptions.from_threshold(
            threshold, strict=strict_mode
        )
        if strict is not None:
            resolved_options = replace(resolved_options, strict=strict_mode)
        if record_mode is not None:
            resolved_options = replace(resolved_options, record_mode=record_mode)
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
                with self._runtime.inference_lock():
                    engine, adapter = self._runtime.ensure()
                    max_context = adapter.capabilities.max_context
                    if max_context is not None and engine is not None:
                        token_count = len(encode(engine.tokenizer, text))
                        if token_count > max_context:
                            raise TextTooLongError(
                                f"text has {token_count} tokens; "
                                f"the export supports at most {max_context}"
                            )
                    plan = self._service.plan(
                        adapter,
                        normalized,
                        record_mode=resolved_options.record_mode,
                    )
                    task_result = self._service.run(
                        adapter,
                        engine,
                        text,
                        normalized,
                        options=resolved_options,
                        plan=plan,
                    )
                    usage = task_result.usage or self._usage(engine, text)
                    latency_ms = (time.perf_counter() - started) * 1000.0
                    result = build_extraction(
                        task_result,
                        model=self.identifier,
                        variant=self.variant,
                        adapter=self.adapter_name,
                        record_mode=plan.record_mode if normalized.records is not None else None,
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
                    attributes=len(result.attributes),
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
        options: ExtractionOptions | None = None,
        request_id: str | None = None,
    ) -> Extraction:
        if isinstance(labels, Mapping):
            entity_map = {str(label): str(description) for label, description in labels.items()}
        elif isinstance(labels, Sequence) and not isinstance(labels, (str, bytes)):
            entity_map = {str(label): str(label) for label in labels}
        else:
            raise InvalidRequestError("labels must be a mapping or a sequence of labels")
        return self.extract(
            text,
            build_schema(entities=entity_map),
            options=options,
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
        options: ExtractionOptions | None = None,
        request_id: str | None = None,
    ) -> Extraction:
        return self.extract(
            text,
            build_schema(relations=relations, entities=entities),
            options=options,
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
        options: ExtractionOptions | None = None,
        request_id: str | None = None,
    ) -> Extraction:
        return self.extract(
            text,
            build_schema(records=records),
            options=options,
            threshold=threshold,
            record_mode=mode,
            request_id=request_id,
        )

    def structure(
        self,
        text: str,
        model: type[Any] | Mapping[str, Any],
        *,
        threshold: float = 0.5,
        options: ExtractionOptions | None = None,
        request_id: str | None = None,
    ) -> Extraction:
        """Extract one Pydantic model or JSON Schema object as a record."""
        if isinstance(model, Mapping):
            schema = ExtractionSchema.from_json_schema(model)
        else:
            schema = ExtractionSchema.from_pydantic(model)
        return self.extract(
            text,
            schema,
            options=options,
            threshold=threshold,
            request_id=request_id,
        )

    def extract_many(
        self,
        texts: Iterable[str],
        schema: SchemaInput,
        *,
        options: ExtractionOptions | None = None,
        threshold: float = 0.5,
        record_mode: str | None = None,
        request_id: str | None = None,
    ) -> list[Extraction]:
        if isinstance(texts, (str, bytes)):
            raise InvalidRequestError("texts must be an iterable of strings, not a string")
        rid = ensure_request_id(request_id)
        return [
            self.extract(
                text,
                schema,
                options=options,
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
        options: ExtractionOptions | None = None,
        threshold: float = 0.5,
        record_mode: str | None = None,
        strict: bool | None = None,
        request_id: str | None = None,
    ) -> Extraction:
        return await asyncio.to_thread(
            self.extract,
            text,
            schema,
            options=options,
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
        options: ExtractionOptions | None = None,
        threshold: float = 0.5,
        record_mode: str | None = None,
        request_id: str | None = None,
    ) -> list[Extraction]:
        return await asyncio.to_thread(
            self.extract_many,
            texts,
            schema,
            options=options,
            threshold=threshold,
            record_mode=record_mode,
            request_id=request_id,
        )

    # ---------------------------------------------------------- custom models
    @classmethod
    def from_pretrained(cls, identifier: str, **kwargs: Any) -> Extractor:
        """Alias for the common ``from_pretrained`` spelling."""
        return cls(identifier, **kwargs)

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
            from .errors import AdapterNotAvailableError

            raise AdapterNotAvailableError(f"custom ONNX model directory not found: {target}")
        if not files:
            from .errors import AdapterNotAvailableError

            raise AdapterNotAvailableError(
                "from_onnx needs files={'role': 'relative/path.onnx', ...}"
            )
        return cls(str(target), adapter=adapter, files=files, **kwargs)

    # --------------------------------------------------------------- helpers
    def _safe_adapter_name(self) -> str | None:
        try:
            return self.adapter_name
        except Exception:  # noqa: BLE001 - diagnostics must be side-effect free
            return None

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
