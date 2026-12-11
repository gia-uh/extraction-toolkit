# Library guide

## Build a schema

```python
from extraction_toolkit import entities, field, record, records, relation, relations, schema

entity_schema = entities({
    "person": "names of people",
    "company": "companies and organizations",
})

relation_schema = relations({
    "works_for": relation("person", "company"),
})

record_schema = records({
    "contact": record(
        fields={
            "name": field("string", "full name", required=True),
            "email": field("string", "email address"),
        },
        cardinality="one",
        anchor="name",
    )
})

full = schema(
    entities={"person": "names of people"},
    relations={"works_for": relation("person", "company")},
    records={
        "contact": record(
            fields={"name": field("string", "full name", required=True)},
            anchor="name",
        )
    },
)
```

`records` without a schema is rejected with `SchemaRequiredError`. Empty
sections are rejected with `InvalidSchemaError`.

## Extract

```python
from extraction_toolkit import Extractor, ExtractionOptions

with Extractor.from_pretrained("gliner2.1-multi", variant="q4f16") as extractor:
    result = extractor.extract(
        text,
        full,
        options=ExtractionOptions(entity_threshold=0.5, relation_threshold=0.6),
    )
    print(result.entities, result.relations, result.records)
```

`structure()` accepts a Pydantic model or a JSON Schema object:

```python
result = extractor.structure(text, CompanyModel)
```

Convenience methods:

```python
extractor.extract_entities(text, {"person": "names of people"})
extractor.extract_relations(text, {"works_for": relation("person", "company")})
extractor.extract_records(text, {"contact": record(...)})
```

## Lifecycle

- `Extractor(...)` is lazy: nothing is loaded until the first extraction or
  `warmup()`.
- `warmup()` loads the adapter and ONNX sessions.
- `close()` is idempotent; the context manager calls it for you.
- `is_loaded`, `capabilities`, `model_info()` and `resolved` are available
  without inference.

## Batch and async

```python
extractor.extract_many(texts, schema)
await extractor.aextract(text, schema)
await extractor.aextract_many(texts, schema)
```

## Results

`Extraction` carries `entities`, `relations`, `records`, `model`, `variant`,
`adapter`, `record_mode`, `usage`, `latency_ms`, `warnings`, `request_id` and
`truncated`. Use `to_payload()` for a JSON-friendly view.

Offsets are half-open code-point offsets over the original text.

## Errors

All expected failures derive from `ExtractionToolkitError` and expose `code` and
`to_dict()`. See [Core API](CORE.md#errors).
