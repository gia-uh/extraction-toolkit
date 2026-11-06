# Recipes

## Long documents

Chunking is explicit. The caller chooses the window and overlap; offsets are
rebased onto the original text.

```python
from extraction_toolkit.pipeline import chunk_text, dedupe_entities, rebase_entity

entities = []
for chunk in chunk_text(long_text, max_chars=4000, overlap=200):
    result = extractor.extract(chunk.text, schema)
    entities.extend(rebase_entity(entity, chunk.start) for entity in result.entities)

entities = dedupe_entities(tuple(entities))
```

## Custom local ONNX

```python
from extraction_toolkit import Extractor

extractor = Extractor.from_onnx(
    "./my-model",
    adapter="gliner_span",
    files={
        "encoder": "encoder.onnx",
        "span_rep": "span_rep.onnx",
        "tokenizer": "tokenizer.json",
    },
)
```

Custom models bypass catalog verification; you own the contract and the license.

## Batch CLI

```bash
xtk extract-batch --model gliner2.5-multi --input rows.jsonl --schema schema.yaml --json
```

Each line of `rows.jsonl` is an object with a `text` field.

## Strict mode

```python
extractor = Extractor("gliner2.5-multi", strict=True)
```

If an adapter truncates the input, `extractor.extract()` raises
`TruncationError` instead of returning a partial result.
