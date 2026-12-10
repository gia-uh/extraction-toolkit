# Core API

## Layers

```
Extractor (extractor.py)
  -> ModelRuntime (runtime.py)
  -> ExtractionService (service.py)
       -> SchemaExtractor (joint/multi-task)
       or Entity/Relation/Record/Attribute protocols
         -> engine/ (ONNX sessions + tokenizer)
```

The core also owns the catalog, the model store, configuration, the registry,
observability, metrics, limits and calibration. It contains no HTTP or CLI
concepts.

## Capabilities

```python
Capabilities(
    tasks=frozenset({"entities", "relations", "records"}),
    architectures=frozenset({"boundary"}),
    decoders={
        "entities": frozenset({"boundary"}),
        "relations": frozenset({"relation_scorer"}),
        "records": frozenset({"fields"}),
    },
    relation_input="joint",
    record_modes=frozenset({"fields"}),
    modalities=frozenset({"text"}),
    languages=("multi", "en"),
)
```

Capabilities belong to the **export/variant**, not to the model id. Rules:

- every requested task must be in `tasks`;
- records require a non-empty `record_modes`;
- `relation_input` declares whether relations need text, mentions or a joint pass;
- fixed-label models reject labels outside `labels`;
- `max_labels` is checked against the schema;
- `record_mode` is resolved from `record_modes`.

## Errors

| Error | Code | When |
|---|---|---|
| `ModelNotFoundError` | `model_not_found` | id is not catalog, cache or path |
| `VariantNotFoundError` | `variant_not_found` | requested variant does not exist |
| `ModelNotDownloadedError` | `model_not_downloaded` | catalog model is not cached |
| `ExportNotVerifiedError` | `export_not_verified` | export did not pass the gate |
| `SchemaRequiredError` | `schema_required` | extraction/records without schema |
| `InvalidSchemaError` | `invalid_schema` | malformed schema |
| `UnsupportedCapabilityError` | `unsupported_capability` | task/decoder not supported |
| `TextTooLongError` | `text_too_long` | input exceeds the declared context |
| `TruncationError` | `truncated_input` | strict mode and truncated input |
| `AdapterContractError` | `adapter_contract_error` | declared task has no protocol |
| `AdapterError` | `adapter_error` | adapter failed |
| `BackendFailureError` | `backend_failure` | ONNX Runtime/tokenizer failed |
| `VerificationError` | `verification_failed` | hash or session check failed |

## Engine

`OnnxEngine` opens sessions by role:

```python
engine.session("encoder")
engine.session("boundary")
engine.tokenizer
```

It never knows prompts or decoding. External ONNX data is handled by ONNX
Runtime; the store declares it as `extra_files` / `GraphSpec.external_data`.

## Store

`ModelStore` resolves a model id into a local directory plus a role -> file map.
It supports `entries`, `get`, `download`, `import_model`, `use`, `delete`,
`verify` and `resolve`. Downloads are atomic and hash-checked.

## Observability

- `request_context()` binds a request id.
- `log_event()` emits one JSON object per event.
- `configure_logging(fmt="json")` switches the CLI/server to JSON logs.

## Extensibility

Third-party adapters can be registered with `register_adapter(name, factory)` or
discovered through the `extraction_toolkit.adapters` entry-point group. Custom
ONNX models need an adapter and a role map.
