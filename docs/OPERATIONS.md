# Operations

## Logs

The core emits structured events (`extract.start`, `extract.end`,
`extract.error`, `model.load`, `model.warmup`, `registry.add`,
`registry.evict`). Configure JSON logs in the CLI/server:

```python
from extraction_toolkit import configure_logging

configure_logging("INFO", "json")
```

Every event carries the active `request_id` when one is bound.

## Metrics

The server exposes `GET /metrics` with Prometheus text exposition:

- `xtk_http_requests_total`
- `xtk_http_request_duration_seconds`
- `xtk_extractions_total`
- `xtk_extraction_duration_seconds`
- `xtk_server_busy_total`

The `Metrics` class is dependency-free and process-local.

## Concurrency

- `RateLimiter`: per-key token bucket, keyed by API key hash or client IP.
- `ConcurrencyGate`: rejects when `max_concurrent` inference calls are active.
- `ModelRegistry`: keeps at most `max_loaded` extractors; a model in use is never
  evicted.

All limits are per process. Multi-worker deployments get one limit per worker;
use a reverse proxy or a shared gateway when you need global limits.

## Readiness

`GET /ready` returns `200` only when the configured default model is warm. A
warmup failure is reported in the body and stays visible until the next
successful warmup.

## Tracing

With the `[tracing]` extra and `tracing=True`, the server emits `xtk.http` and
`xtk.extract` spans. The core does not import OpenTelemetry.

## Model cache

Use `xtk models verify` after downloads and before deployments. Hash mismatches
and missing files fail with `VerificationError`.
