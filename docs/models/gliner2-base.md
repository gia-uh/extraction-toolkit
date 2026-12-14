# GLiNER2 base

- **Catalog id:** `gliner2-base`
- **Contract:** `gliner2_span`
- **Tasks:** entities
- **Records:** not supported by this export
- **Architecture:** DeBERTa-v3-base + schema span head
- **Parameters:** ~200M
- **Languages:** multi
- **Max context:** 512 tokens
- **License:** Apache-2.0

GLiNER2 base is a monolithic ONNX export with the encoder and
span head in one graph. It accepts explicit text/schema positions and returns a
span-score grid.

## Variants

| Variant | Quantization | Size | Role | Source | Install |
| --- | --- | ---: | --- | --- | --- |
| `fp32` * | fp32 | 825.4 MB | default | `lion-ai/gliner2-base-v1-onnx` | `xtk models download gliner2-base --variant fp32` |

`*` marks the default. `xtk models variants gliner2-base` prints the same table from the installed version.

## Reproducibility

### `fp32`

- **Revision:** `5551729ccc76b30395bc9600f2348ec52a87cead`
- **SHA256:**

| Role | File | SHA256 |
| --- | --- | --- |
| `model` | `model.onnx` | `fd35c38c038495693fe783b54df8381de75529e8f6836325f0186f8754d54a3d` |
| `tokenizer` | `tokenizer.json` | `1b7fbabfb4c690bed84c6793bfecae9b8dfe205751b04f9ffd1e76a1e7df9c16` |

- **Verify:** `xtk models verify gliner2-base --variant fp32`

## Evidence

- Integration smoke test: `Steve Jobs`, `Apple Inc.`,
  `Cupertino` and `April 1, 1976` with the expected labels.
- A local `q4` build generated with `tools/quantize_onnx.py` produced the same
  four entities; it is not catalogued because there is no public pinned build.
- No gold F1 suite yet. GLiNER2 records/count heads are not implemented in this
  adapter.

The fixed smoke suite in `bench/results/2026-12-14-smoke.json` matches 1/1 for this model. These are
regression/parity checks, not a general-quality benchmark.
See [Benchmarks](../BENCH.md) and [Variants](../VARIANTS.md).

## Contract notes

The graph inputs are `input_ids`, `attention_mask`,
`text_positions`, `schema_positions` and `span_idx`; the output is
`span_scores`. The adapter renders the schema prompt, maps text words and schema
markers to token positions and decodes the span grid.

## Known limitations

- Entities only. GLiNER2 records/count (`encoder + span_rep +
  count_embed`) belong to a different, multi-file export and are not integrated.
- No relations or attributes.
- Max context is 512 tokens.
- No public quantized variant; use the local `q4` tool path.

## Loading the model

### Library

```python
from extraction_toolkit import Extractor, schema

extractor = Extractor("gliner2-base")  # fp32 default
result = extractor.extract(
    "Steve Jobs founded Apple Inc. in Cupertino on April 1, 1976.",
    schema(entities={
        "person": "people",
        "company": "companies",
        "city": "cities",
        "date": "dates",
    }),
)
print([(e.text, e.label, round(e.score, 3)) for e in result.entities])
```

### CLI

```bash
xtk models download gliner2-base --variant fp32
xtk models use gliner2-base --variant fp32
xtk extract --model gliner2-base \
  --text "Steve Jobs founded Apple Inc. in Cupertino on April 1, 1976." \
  --labels person,company,city,date --json
```

### REST

```json
{
  "model": "gliner2-base@fp32",
  "text": "Steve Jobs founded Apple Inc. in Cupertino on April 1, 1976.",
  "schema": {"entities": {
    "person": "people",
    "company": "companies",
    "city": "cities",
    "date": "dates"
  }}
}
```

## Provenance

Monolithic ONNX export from
`lion-ai/gliner2-base-v1-onnx`, which declares Apache-2.0; the base
`fastino/gliner2-base-v1` checkpoint is also Apache-2.0. Weights are not
bundled. The GLiNER2 multi-file records export is a separate model and adapter.
