# GLiNER-relex large

- **Catalog id:** `gliner-relex-large`
- **Contract:** `gliner_relex`
- **Tasks:** entities, relations
- **Records:** not supported
- **Architecture:** DeBERTa-v3-large + joint relex head
- **Parameters:** ~435M
- **Languages:** en
- **Max context:** 2048 tokens
- **License:** Apache-2.0

GLiNER-relex large is a self-contained joint entity/relation
export. A single ONNX graph returns entity logits, relation indices, relation
logits, relation masks and entity spans; no external relation model is
required.

## Variants

| Variant | Quantization | Size | Role | Source | Install |
| --- | --- | ---: | --- | --- | --- |
| `fp32` * | fp32 | 1869.1 MB | default | `Yoctottainc/gliner-relex-large-v1.0-onnx` | `xtk models download gliner-relex-large --variant fp32` |

`*` marks the default. `xtk models variants gliner-relex-large` prints the same table from the installed version.

## Reproducibility

### `fp32`

- **Revision:** `599738c9c6f725bc8ef8a529bcbd9e3018b876f6`
- **SHA256:**

| Role | File | SHA256 |
| --- | --- | --- |
| `model` | `onnx/model.onnx` | `2bc1f6c9ae8c5432173c1f6ee9f1a93cd0ee5b80a83c9220a02e6b4a924bc69b` |
| `tokenizer` | `tokenizer.json` | `1ff2f7e95fed6049d197bfc2272a50084c899960eea89b8024546d9a8b14a5b9` |
| `gliner_config` | `gliner_config.json` | `009031313c27dbdc255d4e9d85bdfb89f17259ccf4c82e8982ac763c249c1cdb` |

- **Verify:** `xtk models verify gliner-relex-large --variant fp32`

## Evidence

- Integration smoke test: `Alice` person, `Acme` organization,
  `London` location and `Alice → Acme` `works_for` relation.
- A local `q4` build generated with `tools/quantize_onnx.py` produced the same
  entities and relation on the same sentence; it is not catalogued because
  there is no public pinned build.
- No gold F1 suite yet.

The fixed smoke suite in `bench/results/2026-12-14-smoke.json` matches 1/1 for this model. These are
regression/parity checks, not a general-quality benchmark.
See [Benchmarks](../BENCH.md) and [Variants](../VARIANTS.md).

## Contract notes

The adapter renders `<<ENT>> ... <<SEP>> <<REL>> ... <<SEP>>
text`, runs the single graph and decodes entity spans, candidate pairs and
relation logits. Relation duplicates are deduplicated and self-pairs are
skipped.

## Known limitations

- English-only.
- No records or attributes.
- Max context is 2048 tokens.
- Relation quality depends on the entity stage; candidate pairs are adapter
  logic.
- No public quantized variant; use the local `q4` tool path.

## Loading the model

### Library

```python
from extraction_toolkit import Extractor, relation, schema

extractor = Extractor("gliner-relex-large")  # fp32 default
result = extractor.extract(
    "Alice works at Acme in London.",
    schema(
        entities={"person": "people", "organization": "companies", "location": "cities"},
        relations={"works_for": relation("person", "organization")},
    ),
)
print([(e.text, e.label) for e in result.entities])
print([(r.head.text, r.tail.text, r.label) for r in result.relations])
```

### CLI

```bash
xtk models download gliner-relex-large --variant fp32
xtk models use gliner-relex-large --variant fp32
xtk extract --model gliner-relex-large \
  --text "Alice works at Acme in London." \
  --schema schema.yaml --json
```

### REST

```json
{
  "model": "gliner-relex-large@fp32",
  "text": "Alice works at Acme in London.",
  "schema": {
    "entities": {
      "person": "people",
      "organization": "companies",
      "location": "cities"
    },
    "relations": {"works_for": {"head": "person", "tail": "organization"}}
  }
}
```

## Provenance

ONNX export from
`Yoctottainc/gliner-relex-large-v1.0-onnx`, which declares Apache-2.0; the
base GLiNER-relex large checkpoint is also Apache-2.0. Weights are not bundled.
