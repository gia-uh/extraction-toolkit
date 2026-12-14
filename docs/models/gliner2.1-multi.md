# GLiNER 2.1 multi

- **Catalog id:** `gliner2.1-multi`
- **Contract:** `gliner_span`
- **Tasks:** entities
- **Records:** not supported
- **Architecture:** mDeBERTa-v3-base + span grid
- **Parameters:** ~300M
- **Languages:** multi
- **Max context:** 384 tokens
- **License:** Apache-2.0

GLiNER 2.1 multi is the multilingual span-grid baseline. It is a
fused ONNX graph that returns spans and label logits; the toolkit uses it for
zero-shot entity extraction.

## Variants

| Variant | Quantization | Size | Role | Source | Install |
| --- | --- | ---: | --- | --- | --- |
| `fp16` | fp16 | 600.4 MB | quality | `onnx-community/gliner_multi-v2.1` | `xtk models download gliner2.1-multi --variant fp16` |
| `q4f16` * | q4f16 | 471.8 MB | default | `onnx-community/gliner_multi-v2.1` | `xtk models download gliner2.1-multi --variant q4f16` |

`*` marks the default. `xtk models variants gliner2.1-multi` prints the same table from the installed version.

## Reproducibility

### `fp16`

- **Revision:** `6ddaeb9413b0e71ad8457da1aab378a165b24058`
- **SHA256:**

| Role | File | SHA256 |
| --- | --- | --- |
| `model` | `onnx/model_fp16.onnx` | `9cec3c771bfa7e886e029cd013326b13ad7d18f58fac33824f43c106fbdfe920` |
| `tokenizer` | `tokenizer.json` | `914bd3c8fb7b525af9e23b60d0ec7b1248ddb2b99014efd9c02ebeb022f8cab7` |
| `config` | `config.json` | `8aece71b73ca0fbd6dd121ad755deb736e7757d053ced523c2e4959ff446d3f5` |
| `gliner_config` | `gliner_config.json` | `1ef59c57fe6816a155697a5670ca8d0faf0babe13f199a2c2b5b65113399ed72` |

- **Verify:** `xtk models verify gliner2.1-multi --variant fp16`

### `q4f16`

- **Revision:** `6ddaeb9413b0e71ad8457da1aab378a165b24058`
- **SHA256:**

| Role | File | SHA256 |
| --- | --- | --- |
| `model` | `onnx/model_q4f16.onnx` | `11d5f4f5a720931d91429867fc1df22fc507f1878a321ada77a47afa424ff3dc` |
| `tokenizer` | `tokenizer.json` | `914bd3c8fb7b525af9e23b60d0ec7b1248ddb2b99014efd9c02ebeb022f8cab7` |
| `config` | `config.json` | `8aece71b73ca0fbd6dd121ad755deb736e7757d053ced523c2e4959ff446d3f5` |
| `gliner_config` | `gliner_config.json` | `1ef59c57fe6816a155697a5670ca8d0faf0babe13f199a2c2b5b65113399ed72` |

- **Verify:** `xtk models verify gliner2.1-multi --variant q4f16`

## Evidence

- `q4f16` is the default. On the fixed 3-case quantization suite it matches
  1/3 cases exactly and has **F1 0.857** vs **0.842** for `fp16` at threshold
  `0.5` (precision 0.90, recall 0.818).
- `q4f16` finds one more true entity than `fp16` on this suite; it also emits
  one extra span. This is evidence of parity, not a promise for every dataset.
- `int8`/`uint8` are rejected: F1 0.25/0.32 on an earlier small sweep.
- Result file: `bench/results/2026-12-14-quant-gliner2.1-multi.json`.

These are regression/parity checks, not a general-quality benchmark.
See [Benchmarks](../BENCH.md) and [Variants](../VARIANTS.md).

## Contract notes

The model receives `input_ids`, `attention_mask`, a word mask and
a span grid. The adapter maps word offsets back to code points, applies
per-label thresholds and suppresses overlapping spans.

## Known limitations

- No relations, records or attributes.
- Max context is 384 tokens.
- The three-case parity set is small; validate on your own data.
- `int8`/`uint8` builds are intentionally not catalogued.

## Loading the model

### Library

```python
from extraction_toolkit import Extractor, schema

extractor = Extractor("gliner2.1-multi")  # q4f16 default
result = extractor.extract(
    "Steve Jobs founded Apple Inc. in Cupertino.",
    schema(entities={"person": "people", "company": "companies", "city": "cities"}),
)
print([(e.text, e.label, round(e.score, 3)) for e in result.entities])
```

### CLI

```bash
xtk models download gliner2.1-multi --variant q4f16
xtk models use gliner2.1-multi --variant q4f16
xtk extract --model gliner2.1-multi \
  --text "Steve Jobs founded Apple Inc. in Cupertino." \
  --labels person,company,city --json
```

### REST

```json
{
  "model": "gliner2.1-multi@q4f16",
  "text": "Steve Jobs founded Apple Inc. in Cupertino.",
  "schema": {"entities": {"person": "people", "company": "companies", "city": "cities"}}
}
```

## Provenance

ONNX export from `onnx-community/gliner_multi-v2.1`, which has no explicit
license card; the base GLiNER 2.1 checkpoint (`urchade/gliner_multi-v2.1`) is
Apache-2.0. Weights are not bundled. The `q4f16` file is the upstream
weight-only block quantization.
