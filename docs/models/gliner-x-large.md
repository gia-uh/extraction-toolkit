# GLiNER-X large

- **Catalog id:** `gliner-x-large`
- **Contract:** `gliner_span`
- **Tasks:** entities
- **Records:** not supported
- **Architecture:** mT5-large encoder + span grid
- **Parameters:** ~1.2B
- **Languages:** multi
- **Max context:** 1024 tokens
- **License:** CC BY-NC-SA 4.0 (upstream; non-commercial)

GLiNER-X large is an mT5-large encoder with a span grid. It is
the largest entity model in the catalog and the most expensive on CPU.

## Variants

| Variant | Quantization | Size | Role | Source | Install |
| --- | --- | ---: | --- | --- | --- |
| `fp32` * | fp32 | 2434.0 MB | default | `piotrekwitek/gliner-x-large-v0.5-onnx` | `xtk models download gliner-x-large --variant fp32` |

`*` marks the default. `xtk models variants gliner-x-large` prints the same table from the installed version.

## Reproducibility

### `fp32`

- **Revision:** `157a48b5cd30b8dc15ce62b733921008d8c529e7`
- **SHA256:**

| Role | File | SHA256 |
| --- | --- | --- |
| `model` | `model_v05.onnx` | `b8769588efb30d21b6c5618f8d832cba7fe7000b76901ef17764b8467fecaf06` |
| `tokenizer` | `tokenizer.json` | `644a91650f64b0fe5974cefcd293bafa754f014f8f72503ae7940ae652d22b2f` |
| `gliner_config` | `gliner_config.json` | `69614bd5c1e56c158a351bf89680d8c8008090feb378f61e41a433f805bc7dc6` |

External data:

| File | SHA256 |
| --- | --- |
| `model_v05.onnx.data` | `6f05e5aaa1425cbcb00533f472af778e519c9b25659ed73b392aae251afa19e1` |

- **Verify:** `xtk models verify gliner-x-large --variant fp32`

## Evidence

- Integration smoke test: `Steve Jobs` person, `Apple Inc`
  company and `Cupertino` city.
- A local `q4` build generated with `tools/quantize_onnx.py` produced the same
  entities on two sentences; it is not catalogued because there is no public
  pinned build.
- No gold F1 suite yet.

The fixed smoke suite in `bench/results/2026-12-14-smoke.json` matches 1/1 for this model. These are
regression/parity checks, not a general-quality benchmark.
See [Benchmarks](../BENCH.md) and [Variants](../VARIANTS.md).

## Contract notes

The ONNX export is a fused mT5 encoder + span grid with a
separate external-data file. The tokenizer and config are bundled from the
upstream checkpoint. The adapter uses the shared `gliner_span` decoder.

## Known limitations

- **Non-commercial license:** the upstream
  `knowledgator/gliner-x-large-v0.5` checkpoint is CC BY-NC-SA 4.0. This model
  stays catalogued for non-commercial use; commercial use requires permission
  from the upstream rights holder.
- The ONNX repository itself ships only the graph/external data; the cache
  variant adds tokenizer/config from the upstream checkpoint.
- No relations, records or attributes.
- Max context is 1024 tokens; CPU latency is high.
- No public quantized variant; use the local `q4` tool path.

## Loading the model

### Library

```python
from extraction_toolkit import Extractor, schema

extractor = Extractor("gliner-x-large")  # fp32 default
result = extractor.extract(
    "Steve Jobs founded Apple Inc. in Cupertino.",
    schema(entities={"person": "people", "company": "companies", "city": "cities"}),
)
print([(e.text, e.label, round(e.score, 3)) for e in result.entities])
```

### CLI

```bash
xtk models download gliner-x-large --variant fp32
xtk models use gliner-x-large --variant fp32
xtk extract --model gliner-x-large \
  --text "Steve Jobs founded Apple Inc. in Cupertino." \
  --labels person,company,city --json
```

### REST

```json
{
  "model": "gliner-x-large@fp32",
  "text": "Steve Jobs founded Apple Inc. in Cupertino.",
  "schema": {"entities": {"person": "people", "company": "companies", "city": "cities"}}
}
```

## Provenance

Fused ONNX export from
`piotrekwitek/gliner-x-large-v0.5-onnx`, which has no explicit license card;
the tokenizer and `gliner_config.json` come from
`knowledgator/gliner-x-large-v0.5` (**CC BY-NC-SA 4.0, non-commercial**).
Weights are not bundled.
