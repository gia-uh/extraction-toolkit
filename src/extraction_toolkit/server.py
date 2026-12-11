"""REST projection (extra ``[server]``).

The server is a thin, versioned projection of the core:

* ``POST /v1/extract`` — one schema over one text.
* ``POST /v1/extract/batch`` — one schema over several requests.
* ``GET /v1/models`` / ``GET /v1/models/{id}`` — catalog and cache metadata.
* ``GET /v1/info`` / ``GET /health`` / ``GET /ready`` / ``GET /metrics``.

The wire models live in :mod:`extraction_toolkit.contracts`; the server contains
no inference or decoding logic.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import time
from collections.abc import Sequence
from contextlib import asynccontextmanager
from typing import Any

from . import __version__, catalog
from .contracts import (
    ExtractBatchRequest,
    ExtractBatchResponse,
    ExtractRequest,
    ExtractResponse,
    error_payload,
    extraction_response,
    request_kwargs,
    request_schema,
)
from .errors import (
    ExtractionToolkitError,
    ModelNotFoundError,
    ServerBusyError,
)
from .limits import ConcurrencyGate, RateLimiter
from .metrics import Metrics, metric_path
from .observability import (
    configure_logging,
    log_event,
    new_request_id,
    request_context,
)
from .registry import ModelRegistry
from .tracing import configure_tracing, tracing_span

logger = logging.getLogger(__name__)

_STATUS_BY_CODE = {
    "model_not_found": 404,
    "variant_not_found": 404,
    "model_not_downloaded": 404,
    "export_not_verified": 409,
    "schema_required": 422,
    "invalid_schema": 422,
    "invalid_request": 422,
    "unsupported_capability": 422,
    "text_too_long": 413,
    "truncated_input": 422,
    "verification_failed": 500,
    "adapter_not_available": 503,
    "adapter_not_implemented": 501,
    "adapter_error": 500,
    "backend_failure": 500,
    "server_busy": 503,
    "extraction_toolkit_error": 500,
}


def _status_for(error: ExtractionToolkitError) -> int:
    return _STATUS_BY_CODE.get(error.code, 500)


def _error_body(error: ExtractionToolkitError) -> dict[str, Any]:
    return error_payload(
        str(error),
        code=error.code,
        error_type="server_error" if _status_for(error) >= 500 else "invalid_request_error",
    )


def create_app(
    *,
    model: Any | None = None,
    model_id: str | None = None,
    variant: str | None = None,
    home: str | None = None,
    threads: int = 4,
    adapter: Any = None,
    files: dict[str, str] | None = None,
    api_key: str | None = None,
    cors_origins: Sequence[str] = (),
    max_body_mb: float = 16.0,
    timeout_seconds: float = 120.0,
    max_models: int = 2,
    warmup: bool = False,
    max_concurrent: int = 4,
    rate_limit: int = 0,
    rate_window: float = 60.0,
    rate_burst: int | None = None,
    metrics_enabled: bool = True,
    tracing: bool = False,
    log_level: str | int | None = None,
    log_format: str = "text",
) -> Any:
    """Build the FastAPI app. Importing this needs the ``[server]`` extra."""
    try:
        from fastapi import Depends, FastAPI, Header, HTTPException, Request
        from fastapi.exceptions import RequestValidationError
        from fastapi.middleware.cors import CORSMiddleware
        from fastapi.responses import JSONResponse, PlainTextResponse
    except ImportError as error:  # pragma: no cover - depends on environment
        raise ImportError(
            'the REST server needs the [server] extra: pip install "extraction-toolkit[server]"'
        ) from error

    if log_level is not None:
        configure_logging(log_level, log_format)
    if isinstance(cors_origins, str):
        cors_origins = [cors_origins]

    registry = ModelRegistry(
        model=model,
        model_id=model_id,
        variant=variant,
        home=home,
        threads=threads,
        max_loaded=max_models,
        adapter=adapter,
        files=files,
    )
    if warmup:
        registry.warmup_default()

    metrics = Metrics()
    limiter = RateLimiter(rate_limit, rate_window, burst=rate_burst)
    gate = ConcurrencyGate(max_concurrent)
    tracer = configure_tracing(tracing)

    @asynccontextmanager
    async def lifespan(_app: Any) -> Any:
        yield
        log_event(logger, "server.shutdown", model=registry.default_identifier)
        registry.close()

    app = FastAPI(
        title="extraction-toolkit",
        version=__version__,
        description="Local-first encoder extractors: entities, relations and schema-first records.",
        lifespan=lifespan,
    )
    app.state.registry = registry
    app.state.settings = {
        "auth": bool(api_key),
        "contract": "extract-v1",
        "max_body_mb": max_body_mb,
        "timeout_seconds": timeout_seconds,
        "max_concurrent": max_concurrent,
        "rate_limit": rate_limit,
        "rate_window": rate_window,
        "metrics_enabled": metrics_enabled,
        "tracing": bool(tracer),
    }

    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(cors_origins),
            allow_methods=["*"],
            allow_headers=["*"],
        )

    def require_auth(authorization: str | None = Header(default=None)) -> None:
        if not api_key:
            return
        scheme, _, token = (authorization or "").partition(" ")
        if scheme.lower() != "bearer" or not token or not hmac.compare_digest(token, api_key):
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing API key",
                headers={"WWW-Authenticate": "Bearer"},
            )

    protected = [Depends(require_auth)]

    @app.exception_handler(ExtractionToolkitError)
    async def _toolkit_error(_request: Request, error: ExtractionToolkitError) -> JSONResponse:
        status = _status_for(error)
        headers = {}
        if isinstance(error, ServerBusyError):
            headers["Retry-After"] = str(error.retry_after)
        return JSONResponse(_error_body(error), status_code=status, headers=headers)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_request: Request, error: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            error_payload(
                "; ".join(
                    f"{'.'.join(str(part) for part in item.get('loc', ()))}: {item.get('msg', '')}"
                    for item in error.errors()
                ),
                code="invalid_request",
            ),
            status_code=422,
        )

    @app.middleware("http")
    async def _request_middleware(request: Request, call_next: Any) -> Any:
        incoming = request.headers.get("x-request-id")
        rid = incoming.strip() if incoming and len(incoming) <= 128 else new_request_id()
        started = time.perf_counter()
        status = 500
        content_length = int(request.headers.get("content-length") or 0)
        if content_length > int(max_body_mb * 1024 * 1024):
            return JSONResponse(
                error_payload("request body too large", code="request_too_large"),
                status_code=413,
                headers={"x-request-id": rid},
            )
        key = "auth:" + hashlib.sha256(
            (request.headers.get("authorization") or "").encode()
        ).hexdigest()
        if request.client is not None:
            key = "ip:" + str(request.client.host)
        allowed, retry_after = limiter.allow(key) if request.url.path.startswith("/v1/") else (True, 0.0)
        if not allowed:
            return JSONResponse(
                error_payload("rate limit exceeded", code="rate_limited"),
                status_code=429,
                headers={"Retry-After": str(retry_after), "x-request-id": rid},
            )
        response: Any | None = None
        with request_context(rid):
            try:
                with tracing_span(
                    tracer,
                    "xtk.http",
                    method=request.method,
                    route=metric_path(request.url.path),
                ):
                    response = await call_next(request)
                status = response.status_code
                return response
            finally:
                elapsed = time.perf_counter() - started
                path = metric_path(request.url.path)
                if metrics_enabled:
                    metrics.inc(
                        "xtk_http_requests_total",
                        {"method": request.method, "route": path, "status": str(status)},
                    )
                    metrics.observe(
                        "xtk_http_request_duration_seconds",
                        elapsed,
                        {"method": request.method, "route": path},
                    )
                log_event(
                    logger,
                    "http.request",
                    request_id=rid,
                    method=request.method,
                    path=request.url.path,
                    status=status,
                    latency_ms=round(elapsed * 1000.0, 3),
                )
                if response is not None:
                    response.headers["x-request-id"] = rid

    async def run(func: Any, *args: Any, **kwargs: Any) -> Any:
        if not await gate.try_acquire():
            metrics.inc("xtk_server_busy_total")
            raise ServerBusyError("server is at capacity; retry later", retry_after=1.0)
        try:
            future = asyncio.to_thread(func, *args, **kwargs)
            if timeout_seconds and timeout_seconds > 0:
                return await asyncio.wait_for(future, timeout=timeout_seconds)
            return await future
        except TimeoutError as error:
            raise ServerBusyError("extraction timed out", retry_after=1.0) from error
        finally:
            await gate.release()

    @app.get("/health", tags=["meta"])
    @app.get("/v1/health", tags=["meta"])
    async def health() -> dict[str, Any]:
        return {"status": "ok", "version": __version__}

    @app.get("/ready", tags=["meta"])
    @app.get("/v1/ready", tags=["meta"])
    async def ready() -> Any:
        ok, detail = registry.is_ready()
        return JSONResponse({"ready": ok, **detail}, status_code=200 if ok else 503)

    @app.get("/v1/info", tags=["meta"])
    async def info() -> dict[str, Any]:
        current = registry.store.current()
        current_variant = registry.store.current_variant()
        return {
            "name": "extraction-toolkit",
            "version": __version__,
            "contract": "extract-v1",
            "default_model": registry.default_identifier,
            "default_variant": registry.default_variant,
            "current": current,
            "current_variant": current_variant,
            "current_alias": (
                f"{current}@{current_variant}"
                if current is not None and current_variant is not None
                else current
            ),
            "catalog_size": len(catalog.CATALOG),
            "settings": app.state.settings,
        }

    @app.get("/v1/models", tags=["models"], dependencies=protected)
    async def list_models() -> dict[str, Any]:
        entries = registry.store.entries()
        current = registry.store.current()
        current_variant = registry.store.current_variant()
        cached_by_model: dict[str, dict[str, Any]] = {}
        for entry in entries:
            cached_by_model.setdefault(entry.identifier, {})[entry.variant] = entry

        models = []
        for model in catalog.CATALOG:
            payload = model.info.to_dict()
            model_cache = cached_by_model.get(model.id, {})
            cached_names = sorted(model_cache)
            payload["cached_variants"] = cached_names
            payload["current"] = model.id == current
            payload["current_variant"] = current_variant if model.id == current else None
            for variant in payload["variants"]:
                variant["alias"] = f"{model.id}@{variant['name']}"
                variant["default"] = variant["name"] == payload["default_variant"]
                variant["cached"] = variant["name"] in cached_names
                variant["catalog"] = True
            for name, entry in sorted(model_cache.items()):
                if any(variant["name"] == name for variant in payload["variants"]):
                    continue
                payload["variants"].append(
                    {
                        "name": name,
                        "alias": f"{model.id}@{name}",
                        "quant": "local",
                        "size_mb": round(entry.size_bytes / 1e6, 1),
                        "role": "local",
                        "default": False,
                        "current": model.id == current and current_variant == name,
                        "cached": True,
                        "catalog": False,
                        "path": str(entry.path),
                        "select": f"xtk models use {model.id}@{name}",
                    }
                )
            models.append(payload)

        catalog_ids = {model.id for model in catalog.CATALOG}
        for entry in entries:
            if entry.identifier in catalog_ids:
                continue
            models.append(
                {
                    "id": entry.identifier,
                    "variant": entry.variant,
                    "alias": f"{entry.identifier}@{entry.variant}",
                    "contract": entry.contract or entry.adapter,
                    "adapter": entry.adapter,
                    "status": "cached",
                    "cached": True,
                    "current": entry.identifier == current,
                    "capabilities": (
                        entry.capabilities.to_dict() if entry.capabilities is not None else None
                    ),
                    "files": dict(entry.files),
                }
            )
        return {
            "models": models,
            "current": current,
            "current_variant": current_variant,
        }

    @app.get("/v1/models/{model_name:path}", tags=["models"], dependencies=protected)
    async def get_model(model_name: str) -> dict[str, Any]:
        base, selected_variant = catalog.parse_alias(model_name)
        model = catalog.get(base)
        if model is not None:
            if selected_variant is not None:
                catalog.select_variant(model, selected_variant)
            payload = model.info.to_dict()
            payload["selected_variant"] = selected_variant
            return payload
        entry = registry.store.get(model_name)
        if entry is not None:
            return {
                "id": entry.identifier,
                "variant": entry.variant,
                "alias": f"{entry.identifier}@{entry.variant}",
                "status": "custom",
                "files": dict(entry.files),
                "adapter": entry.adapter,
                "origin": entry.origin,
            }
        raise ModelNotFoundError(f"unknown model {model_name!r}")

    @app.post("/v1/extract", response_model=ExtractResponse, tags=["extract"], dependencies=protected)
    async def extract(request: ExtractRequest) -> ExtractResponse:
        started = time.perf_counter()
        with registry.acquire(request.model, request.variant) as extractor:
            result = await run(
                extractor.extract,
                request.text,
                request_schema(request),
                **request_kwargs(request),
            )
        if metrics_enabled:
            metrics.inc(
                "xtk_extractions_total",
                {"model": result.model or "", "variant": result.variant or "", "status": "ok"},
            )
            metrics.observe(
                "xtk_extraction_duration_seconds",
                time.perf_counter() - started,
                {"model": result.model or "", "variant": result.variant or ""},
            )
        return extraction_response(result)

    @app.post(
        "/v1/extract/batch",
        response_model=ExtractBatchResponse,
        tags=["extract"],
        dependencies=protected,
    )
    async def extract_batch(batch: ExtractBatchRequest) -> ExtractBatchResponse:
        results: list[ExtractResponse] = []
        for request in batch.requests:
            started = time.perf_counter()
            with registry.acquire(request.model, request.variant) as extractor:
                result = await run(
                    extractor.extract,
                    request.text,
                    request_schema(request),
                    **request_kwargs(request),
                )
            if metrics_enabled:
                metrics.inc(
                    "xtk_extractions_total",
                    {"model": result.model or "", "variant": result.variant or "", "status": "ok"},
                )
                metrics.observe(
                    "xtk_extraction_duration_seconds",
                    time.perf_counter() - started,
                    {"model": result.model or "", "variant": result.variant or ""},
                )
            results.append(extraction_response(result))
        return ExtractBatchResponse(results=results)

    @app.get("/metrics", include_in_schema=False)
    async def prometheus() -> Any:
        if not metrics_enabled:
            return PlainTextResponse("", status_code=404)
        return PlainTextResponse(metrics.render(), media_type="text/plain; version=0.0.4")

    return app


__all__ = ["create_app"]
