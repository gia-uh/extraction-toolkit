# REST

The server is optional: install `extraction-toolkit[server]` and run:

```bash
xtk serve --model gliner2.5-multi --port 8000
```

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health`, `/v1/health` | liveness |
| `GET` | `/ready`, `/v1/ready` | readiness (model warm) |
| `GET` | `/v1/info` | version, catalog and settings |
| `GET` | `/v1/models` | catalog metadata |
| `GET` | `/v1/models/{id}` | one model or cached custom model |
| `POST` | `/v1/extract` | one extraction |
| `POST` | `/v1/extract/batch` | up to 64 extractions |
| `GET` | `/metrics` | Prometheus text exposition |

## Selecting a quantization

The canonical selector is the model alias `id@variant` in the standard
`model` field:

```json
{"model": "gliner2.1-multi@q4f16", "text": "...", "schema": {...}}
```

The optional top-level `variant` field is a local extension; new clients should
prefer the alias. `GET /v1/models` returns every variant with `alias`, `cached`,
`default`, `quant`, `role` and `parity`; each model also has
`cached_variants`, `current` and `current_variant`. `GET /v1/info` exposes the
current selection as `current`, `current_variant` and `current_alias`.

## Extract request

```http
POST /v1/extract
{
  "model": "gliner2.1-multi@q4f16",
  "text": "María López trabaja en Acme; su email es maria@acme.com.",
  "schema": {
    "records": {
      "contact": {
        "fields": {
          "name": {"type": "string", "description": "full name", "required": true},
          "company": {"type": "string", "description": "employer"},
          "email": {"type": "string", "description": "email address"}
        },
        "anchor": "name",
        "cardinality": "one"
      }
    }
  },
  "threshold": 0.5,
  "options": {
    "entity_threshold": 0.5,
    "relation_threshold": 0.6,
    "record_threshold": 0.5
  }
}
```

## Extract response

```json
{
  "model": "gliner2.1-multi",
  "variant": "q4f16",
  "adapter": "gliner_span",
  "record_mode": "fields",
  "entities": [],
  "relations": [],
  "attributes": [],
  "records": [
    {
      "type": "contact",
      "fields": {
        "name": "María López",
        "company": "Acme",
        "email": "maria@acme.com"
      },
      "evidence": {
        "name": [{"text": "María López", "label": "name", "start": 0, "end": 11, "score": 0.9}]
      },
      "score": 0.8
    }
  ],
  "usage": {"input_tokens": 20, "output_tokens": 0, "total_tokens": 20, "estimated": true},
  "latency_ms": 38.4,
  "warnings": [],
  "request_id": "req_...",
  "truncated": false
}
```

## Errors

The error envelope is:

```json
{
  "error": {
    "code": "unsupported_capability",
    "message": "model 'gliner2.1-multi' does not support record extraction",
    "type": "invalid_request_error"
  }
}
```

Expected codes: `model_not_found`, `variant_not_found`,
`model_not_downloaded`, `export_not_verified`, `schema_required`,
`invalid_schema`, `invalid_request`, `unsupported_capability`, `text_too_long`,
`truncated_input`, `verification_failed`, `adapter_not_available`,
`adapter_not_implemented`, `adapter_error`, `backend_failure`, `server_busy`.

## Auth, limits and concurrency

- Bearer auth is enabled with `--api-key` / `api_key=`.
- `rate_limit`, `rate_window`, `rate_burst` configure a per-key token bucket.
- `max_concurrent` bounds inference; the gate rejects with `503` instead of
  building a queue.
- `max_body_mb` and `timeout_seconds` bound request size and latency.
