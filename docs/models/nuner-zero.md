# NuNER Zero

- **Catalog id:** `nuner-zero`
- **Contract:** `nuner_zero`
- **Tasks:** entities
- **Records:** not supported
- **Architecture:** DeBERTa-v3-large + token/marker head
- **Parameters:** ~300M
- **Languages:** en
- **Max context:** 384 tokens
- **License:** MIT

NuNER Zero is a token/marker entity model. It is useful for
long entities and domains where a span-grid model fragments words; the adapter
merges positive tokens into spans and maps offsets back to code points.

## Variants

| Variant | Quantization | Size | Role | Source | Install |
| --- | --- | ---: | --- | --- | --- |
| `fp16` | fp16 | 912.4 MB | quality | `onnx-community/NuNER_Zero` | `xtk models download nuner-zero --variant fp16` |
| `q4f16` * | q4f16 | 551.4 MB | default | `onnx-community/NuNER_Zero` | `xtk models download nuner-zero --variant q4f16` |

`*` marks the default. `xtk models variants nuner-zero` prints the same table from the installed version.

## Reproducibility

### `fp16`

- **Revision:** `fe2a966130fe3ca7d4c2d1a6366745776f53c021`
- **SHA256:**

| Role | File | SHA256 |
| --- | --- | --- |
| `model` | `onnx/model_fp16.onnx` | `b7d8fe77ddc8d1ce5a4093b8b6e1a05f6d0cb47712a96d0cbcc627954d863033` |
| `tokenizer` | `tokenizer.json` | `677203884d026e721115cf0daccf70ec4239545a13d6619e3e66d7151e0c9ce3` |
| `config` | `config.json` | `8aece71b73ca0fbd6dd121ad755deb736e7757d053ced523c2e4959ff446d3f5` |
| `gliner_config` | `gliner_config.json` | `aebbf937fd8dcc2502141db616cc5862e61020c2b41520faeb7da5e1b81d32b4` |

- **Verify:** `xtk models verify nuner-zero --variant fp16`

### `q4f16`

- **Revision:** `fe2a966130fe3ca7d4c2d1a6366745776f53c021`
- **SHA256:**

| Role | File | SHA256 |
| --- | --- | --- |
| `model` | `onnx/model_q4f16.onnx` | `c8e5f2cfd079c67609b4b06e7619b4abe38a27c214e04850ff14de7c0a3a691d` |
| `tokenizer` | `tokenizer.json` | `677203884d026e721115cf0daccf70ec4239545a13d6619e3e66d7151e0c9ce3` |
| `config` | `config.json` | `8aece71b73ca0fbd6dd121ad755deb736e7757d053ced523c2e4959ff446d3f5` |
| `gliner_config` | `gliner_config.json` | `aebbf937fd8dcc2502141db616cc5862e61020c2b41520faeb7da5e1b81d32b4` |

- **Verify:** `xtk models verify nuner-zero --variant q4f16`

## Evidence

- `q4f16` is the default: both `q4f16` and `fp16` match **2/2** cases
  (F1 1.00) on the fixed quantization suite.
- Multi-word names can still be split at the token level (for example
  `Barack` + `Obama`); that is a model contract limitation, not a quantization
  difference.
- `int8` is not catalogued because results vary between sentences.
- Result file: `bench/results/2026-12-14-quant-nuner-zero.json`.

These are regression/parity checks, not a general-quality benchmark.
See [Benchmarks](../BENCH.md) and [Variants](../VARIANTS.md).

## Contract notes

The export is a fused token/marker graph. The adapter lower-cases
labels, decodes token scores, merges contiguous positive tokens and maps the
result to original code-point offsets.

## Known limitations

- English-only.
- No relations, records or attributes.
- Multi-word names can be split unless the caller merges adjacent spans.
- Max context is 384 tokens.
- The two-case parity set is small; validate on your own data.

## Loading the model

### Library

```python
from extraction_toolkit import Extractor, schema

extractor = Extractor("nuner-zero")  # q4f16 default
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
xtk models download nuner-zero --variant q4f16
xtk models use nuner-zero --variant q4f16
xtk extract --model nuner-zero \
  --text "Alice works at Acme in London." \
  --labels person,organization,location --json
```

### REST

```json
{
  "model": "nuner-zero@q4f16",
  "text": "Alice works at Acme in London.",
  "schema": {"entities": {
    "person": "names of people",
    "organization": "companies",
    "location": "cities"
  }}
}
```

## Provenance

ONNX export from `onnx-community/NuNER_Zero`, which has no explicit license card; the base
NuNER Zero checkpoint (`numind/NuNER_Zero`) is MIT. Weights are not bundled.
