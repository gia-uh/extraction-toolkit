# NuNER Zero span

- **Catalog id:** `nuner-zero-span`
- **Contract:** `nuner_zero`
- **Tasks:** entities
- **Records:** not supported
- **Architecture:** DeBERTa-v3-large + span marker head
- **Parameters:** ~300M
- **Languages:** en
- **Max context:** 384 tokens
- **License:** MIT

NuNER Zero span is the long-span/marker variant of NuNER
Zero. It emits span-level entities rather than the token-level output of the
base checkpoint.

## Variants

| Variant | Quantization | Size | Role | Source | Install |
| --- | --- | ---: | --- | --- | --- |
| `fp16` | fp16 | 912.4 MB | quality | `onnx-community/NuNER_Zero-span` | `xtk models download nuner-zero-span --variant fp16` |
| `q4f16` * | q4f16 | 551.4 MB | default | `onnx-community/NuNER_Zero-span` | `xtk models download nuner-zero-span --variant q4f16` |

`*` marks the default. `xtk models variants nuner-zero-span` prints the same table from the installed version.

## Reproducibility

### `fp16`

- **Revision:** `d1d6eec6228f60f75b3ffdea099b6841c0b16b56`
- **SHA256:**

| Role | File | SHA256 |
| --- | --- | --- |
| `model` | `onnx/model_fp16.onnx` | `3b979942c40b82d7eca261fc54895ef6f20d07b1aea9d2a964058056a48e8bca` |
| `tokenizer` | `tokenizer.json` | `677203884d026e721115cf0daccf70ec4239545a13d6619e3e66d7151e0c9ce3` |
| `config` | `config.json` | `8aece71b73ca0fbd6dd121ad755deb736e7757d053ced523c2e4959ff446d3f5` |
| `gliner_config` | `gliner_config.json` | `8ae97b2564f99480473950d7a03e7d5426fea03dff812da9f521004359e71bcc` |

- **Verify:** `xtk models verify nuner-zero-span --variant fp16`

### `q4f16`

- **Revision:** `d1d6eec6228f60f75b3ffdea099b6841c0b16b56`
- **SHA256:**

| Role | File | SHA256 |
| --- | --- | --- |
| `model` | `onnx/model_q4f16.onnx` | `7b532fd3ddd27197e1ab32254b008f5fb0ff3723276dcc252c8aec0eb4350b11` |
| `tokenizer` | `tokenizer.json` | `677203884d026e721115cf0daccf70ec4239545a13d6619e3e66d7151e0c9ce3` |
| `config` | `config.json` | `8aece71b73ca0fbd6dd121ad755deb736e7757d053ced523c2e4959ff446d3f5` |
| `gliner_config` | `gliner_config.json` | `8ae97b2564f99480473950d7a03e7d5426fea03dff812da9f521004359e71bcc` |

- **Verify:** `xtk models verify nuner-zero-span --variant q4f16`

## Evidence

- `q4f16` is the default: both `q4f16` and `fp16` match **2/2** cases
  (F1 1.00) on the fixed quantization suite.
- The span variant avoids the token-splitting limitation of `nuner-zero` on
  multi-word names.
- `int8` is not catalogued: it returned no entities at threshold `0.5` on one
  of the smoke sentences and all-person candidates on another.
- Result file: `bench/results/2026-12-14-quant-nuner-zero-span.json`.

These are regression/parity checks, not a general-quality benchmark.
See [Benchmarks](../BENCH.md) and [Variants](../VARIANTS.md).

## Contract notes

The export uses the same `nuner_zero` adapter contract but a
marker/span head. The adapter decodes spans directly and returns code-point
offsets.

## Known limitations

- English-only.
- No relations, records or attributes.
- Max context is 384 tokens.
- The two-case parity set is small; validate on your own data.

## Loading the model

### Library

```python
from extraction_toolkit import Extractor, schema

extractor = Extractor("nuner-zero-span")  # q4f16 default
result = extractor.extract(
    "Alice works at Acme in London.",
    schema(entities={
        "person": "names of people",
        "organization": "companies",
        "location": "cities",
    }),
)
print([(e.text, e.label, round(e.score, 3)) for e in result.entities])
```

### CLI

```bash
xtk models download nuner-zero-span --variant q4f16
xtk models use nuner-zero-span --variant q4f16
xtk extract --model nuner-zero-span \
  --text "Alice works at Acme in London." \
  --labels person,organization,location --json
```

### REST

```json
{
  "model": "nuner-zero-span@q4f16",
  "text": "Alice works at Acme in London.",
  "schema": {"entities": {
    "person": "names of people",
    "organization": "companies",
    "location": "cities"
  }}
}
```

## Provenance

ONNX export from `onnx-community/NuNER_Zero-span`, which has no explicit license card; the base
NuNER Zero checkpoint (`numind/NuNER_Zero-span`) is MIT. Weights are not bundled.
