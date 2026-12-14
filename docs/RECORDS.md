# Records

A `Record` is **an instance of the caller's schema**: `type`, `fields` and
`evidence`. It is not a form, a card or a document.

## Schema-first, always

```python
from extraction_toolkit import field, record, records

schema = records({
    "contact": record(
        fields={
            "name": field("string", "full name", required=True),
            "company": field("string", "employer"),
            "email": field("string", "email address"),
            "newsletter": field("bool", "subscribed to the newsletter"),
        },
        cardinality="many",
        anchor="name",
    )
})
```

Without a schema, `Extractor.extract_records()` / `extract()` raises
`SchemaRequiredError`. There is no open record extraction.

## Decoders

| Decoder | Schema use | Model output | Record assembly |
|---|---|---|---|
| `fields` | each field becomes a query | independent spans | adapter groups by anchor/cardinality and normalizes |
| `head` | schema is passed to a record head | record-level output | model; adapter translates |

The decoder is declared by the export's `Capabilities.record_modes`. The caller
may request a mode, but if the export does not support it the result is
`UnsupportedCapabilityError`, never a silent empty list.

## Field types and modes

| Type | Normalized value |
|---|---|
| `string` | `str` |
| `number` | `int` or `float` |
| `date` | source text; ISO normalization is not implemented in the `fields` adapter |
| `bool` | `bool` |
| `enum` | one of `choices` |

`mode="verbatim"` is the current default. The schema accepts
`mode="normalize"`, but the `fields` adapter only normalizes `bool`, `number`
and `enum`; date normalization is not implemented. Nested `record` and `list`
fields are schema-valid but currently return `None`/`[]` in the real adapter.
Every non-normalized field keeps its evidence span.

## Anchor and cardinality

- `cardinality="one"` returns at most one record.
- `cardinality="many"` returns several; `anchor` identifies the instance.
- If a `many` record has no anchor, the adapter uses the first required field and
  reports a warning.

## Evidence

`Record.evidence` maps field names to the entity spans that support them:

```python
record.evidence["name"]  # (Entity(text="María López", start=0, end=11, ...),)
```

Offsets are half-open code-point offsets over the original text.
