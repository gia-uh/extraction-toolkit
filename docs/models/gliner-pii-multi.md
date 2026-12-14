# GLiNER PII multi

- **Catalog id:** `gliner-pii-multi`
- **Contract:** `gliner_pii`
- **Tasks:** entities
- **Records:** not supported
- **Architecture:** mDeBERTa-v3-base + span grid
- **Parameters:** ~300M
- **Languages:** multi
- **Max context:** 384 tokens
- **License:** Apache-2.0 base checkpoint; the onnx-community export has no explicit license card; the q8emb4 conversion declares Apache-2.0.

GLiNER PII multi is a multilingual PII span model. Labels are
caller-defined; the catalog ships `fp16`, `q4f16` and a `q8emb4` edge build.

## Variants

| Variant | Quantization | Size | Role | Source | Install |
| --- | --- | ---: | --- | --- | --- |
| `fp16` | fp16 | 579.7 MB | quality | `onnx-community/gliner_multi_pii-v1` | `xtk models download gliner-pii-multi --variant fp16` |
| `q4f16` * | q4f16 | 471.8 MB | default | `onnx-community/gliner_multi_pii-v1` | `xtk models download gliner-pii-multi --variant q4f16` |
| `q8emb4` | q8emb4 | 293.0 MB | edge | `greg-gajda/gliner_multi_pii-v1-onnx-q8-emb4` | `xtk models download gliner-pii-multi --variant q8emb4` |

`*` marks the default. `xtk models variants gliner-pii-multi` prints the same table from the installed version.

## Reproducibility

### `fp16`

- **Revision:** `2e0397a7e8a250d76c37122232b3cbde42c8d629`
- **SHA256:**

| Role | File | SHA256 |
| --- | --- | --- |
| `model` | `onnx/model_fp16.onnx` | `e756837e13d16ef832f6cd9fca473c2c3dd1eb232cab13e6443d958d608e797b` |
| `tokenizer` | `tokenizer.json` | `914bd3c8fb7b525af9e23b60d0ec7b1248ddb2b99014efd9c02ebeb022f8cab7` |
| `config` | `config.json` | `8aece71b73ca0fbd6dd121ad755deb736e7757d053ced523c2e4959ff446d3f5` |
| `gliner_config` | `gliner_config.json` | `69e141f7fe1864e0d81ab0e542c68387d588db62393bcd93b471d54dcf0f5c16` |

- **Verify:** `xtk models verify gliner-pii-multi --variant fp16`

### `q4f16`

- **Revision:** `2e0397a7e8a250d76c37122232b3cbde42c8d629`
- **SHA256:**

| Role | File | SHA256 |
| --- | --- | --- |
| `model` | `onnx/model_q4f16.onnx` | `a15335d32a5c4e13a89e470aa19593a0ebdd14847c1d6e8350afc7f825607d16` |
| `tokenizer` | `tokenizer.json` | `914bd3c8fb7b525af9e23b60d0ec7b1248ddb2b99014efd9c02ebeb022f8cab7` |
| `config` | `config.json` | `8aece71b73ca0fbd6dd121ad755deb736e7757d053ced523c2e4959ff446d3f5` |
| `gliner_config` | `gliner_config.json` | `69e141f7fe1864e0d81ab0e542c68387d588db62393bcd93b471d54dcf0f5c16` |

- **Verify:** `xtk models verify gliner-pii-multi --variant q4f16`

### `q8emb4`

- **Revision:** `6f0fb72527ee7b344a9a0071dd10a90f93d45e2e`
- **SHA256:**

| Role | File | SHA256 |
| --- | --- | --- |
| `model` | `model_q8_emb4.onnx` | `bee75d24aefc09df9b02136c846846c8e827b6122bf4ccada6ef00960f9ccae2` |
| `tokenizer` | `tokenizer.json` | `c5b8041501fcdee792b9b112dd592861f04391a24633a73fd9f05aaaf6e8eff1` |
| `gliner_config` | `gliner_config.json` | `5e77904c4332c4477097c726b8f9dd7029c351e1ed010da0253be524f046c09b` |

- **Verify:** `xtk models verify gliner-pii-multi --variant q8emb4`

## Evidence

- `q4f16` is the default: on the fixed 15-case PII suite, `q4f16`, `fp16` and
  `q8emb4` all match **13/15** cases with **F1 0.926** (precision 0.926, recall
  0.926). The two misses are the same in all three builds.
- `q8emb4` is the smallest edge build (293 MB) and had the lowest measured
  p50 in this run (~21 ms vs ~86 ms for `q4f16` and ~98 ms for `fp16`), but it
  uses `GatherBlockQuantized` and is a community conversion.
- The q8emb4 upstream card reports **33/41** vs **35/41** for a different
  41-item sample. That is why it is `edge`, not the default.
- Dynamic `int8` is rejected: **F1 0.486**, 2/15 exact cases. `uint8` is also
  rejected from the smaller sweep.
- Result file: `bench/results/2026-12-14-quant-pii.json`.

These are regression/parity checks, not a general-quality benchmark.
See [Benchmarks](../BENCH.md) and [Variants](../VARIANTS.md).

## Contract notes

The export uses the shared GLiNER span-grid decoder. The caller
provides PII labels and descriptions; the adapter returns entity spans, labels
and sigmoid scores with code-point offsets.

## Known limitations

- Multilingual, but PII patterns vary by country; validate on your
  locale.
- No relations, records or attributes.
- Max context is 384 tokens.
- The q8emb4 build uses `GatherBlockQuantized`; the upstream card recommends
  ONNX Runtime ≥1.31. It loaded here with 1.22.1, but pin and test your runtime.
- The 15-case parity suite is small; the upstream 41-item sample shows a small
  difference. Validate before redaction use.

## Loading the model

### Library

```python
from extraction_toolkit import Extractor, schema

extractor = Extractor("gliner-pii-multi")  # q4f16 default
result = extractor.extract(
    "Contact john@acme.com or +1 555 0100.",
    schema(entities={
        "email": "email addresses",
        "phone": "phone numbers",
    }),
)
print([(e.text, e.label, round(e.score, 3)) for e in result.entities])
```

### CLI

```bash
xtk models download gliner-pii-multi --variant q4f16
xtk models use gliner-pii-multi --variant q4f16
xtk extract --model gliner-pii-multi \
  --text "Contact john@acme.com or +1 555 0100." \
  --labels email,phone --json

# Smallest edge build (293 MB)
xtk models download gliner-pii-multi --variant q8emb4
```

### REST

```json
{
  "model": "gliner-pii-multi@q4f16",
  "text": "Contact john@acme.com or +1 555 0100.",
  "schema": {"entities": {
    "email": "email addresses",
    "phone": "phone numbers"
  }}
}
```

## Provenance

Base PII checkpoint `urchade/gliner_multi_pii-v1` is
Apache-2.0. The `onnx-community/gliner_multi_pii-v1` export has no explicit
license card; the `greg-gajda` q8emb4 conversion declares Apache-2.0. Review
upstream terms before commercial redistribution.
