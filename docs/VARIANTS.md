# Variants and quantization

A **variant** is one downloadable build of a model. It owns its graphs, files,
hashes, revision, size and measured parity.

```python
Variant(
    name="fp16",
    repo="org/model-onnx",
    graphs=(
        GraphSpec(role="encoder", file="encoder.onnx", sha256="..."),
        GraphSpec(role="boundary", file="boundary.onnx", sha256="..."),
        GraphSpec(role="tokenizer", file="tokenizer.json", sha256="..."),
    ),
    quant="fp16",
    size_mb=577.1,
    role="default",
    revision="...",
)
```

## Roles

| Role | Meaning |
|---|---|
| `default` | normal choice |
| `quality` | larger/slower build with the best quality |
| `edge` | smaller build for constrained hardware |

The first `default` variant is selected when the caller does not pass a variant.

## Aliases

REST and CLI accept the standard `id@variant` form:

```
gliner2.5-multi@fp16
```

There is no separate non-standard `variant` field in the wire contract; the
optional `variant` field is a local convenience.

## Hashes

Every graph and external-data file can pin a SHA256. `xtk models verify` checks
the files and opens each ONNX session. A missing or mismatched hash fails with
`VerificationError`.

## Quantized variants

Quantization is useful on CPU-only hosts, but not every quantized graph keeps
the extraction quality of its reference build. The toolkit therefore catalogues
only quantized variants that were measured on a small schema-extraction gold
set, not every file an upstream repository happens to publish.

### Supported: `q4f16`

`q4f16` is weight-only 4-bit quantization (`MatMulNBits`, block size 32) with
fp16 activations. It is the best pre-quantized option for these models: it
keeps the reference quality while reducing the model file.

| Model | Reference | `q4f16` | Size change | Gold F1 (reference → q4f16) |
|---|---|---|---|---|
| `gliner2.1-multi` | `fp16` 600.4 MB | 471.8 MB | −21% | 0.77 → **0.97** |
| `nuner-zero` | `fp16` 912.4 MB | 551.4 MB | −40% | 0.71 → **0.71** |
| `nuner-zero-span` | `fp16` 912.4 MB | 551.4 MB | −40% | 1.00 → **1.00** |
| `gliner-pii-multi` | `fp16` 579.7 MB | 471.8 MB | −19% | 1.00 → **1.00** |

The F1 numbers come from a small gold set (person/company/city/date, PII email
and phone, and NuNER entity prompts) evaluated at the default threshold `0.5`.
They are a guardrail, not a benchmark. In particular:

- `gliner2.1-multi@q4f16` finds **more** true entities than the fp16 build at
  threshold `0.5` because the quantized logits are calibrated differently.
- `nuner-zero` splits multi-word names at the token level in both builds, so
  its absolute score is lower for reasons unrelated to quantization.
- `nuner-zero-span@q4f16` keeps the span-level output and matches the fp16
  entities in the gold set.

Use it with the normal variant controls:

```bash
xtk models download gliner2.1-multi --variant q4f16
xtk models use gliner2.1-multi --variant q4f16

xtk extract \
  --model gliner2.1-multi \
  --variant q4f16 \
  --text 'Steve Jobs founded Apple Inc. in Cupertino.' \
  --labels person,company,city
```

```python
from extraction_toolkit import Extractor, schema

extractor = Extractor("gliner-pii-multi", variant="q4f16")
result = extractor.extract(
    "Contact john@acme.com or +1 555 0100.",
    schema(entities={"email": "email addresses", "phone": "phone numbers"}),
)
```

REST callers pass the same variant field:

```json
{
  "model": "gliner2.1-multi",
  "variant": "q4f16",
  "text": "Steve Jobs founded Apple Inc. in Cupertino.",
  "schema": {"entities": {"person": "people", "company": "companies"}}
}
```

### Rejected: dynamic `int8` and `uint8`

The upstream repositories also publish `model_int8.onnx`,
`model_quantized.onnx` and `model_uint8.onnx`. They are much faster on CPU
(about 6–7× in our smoke runs) but they use dynamic activation quantization,
which breaks the scoring behaviour of these small GLiNER heads. They are
**not** catalogued:

| Model | Variant | Size | Gold F1 | Reference F1 |
|---|---|---|---|---|
| `gliner2.1-multi` | `int8` / `uint8` | 349.1 MB | 0.25 / 0.32 | 0.77 |
| `gliner-pii-multi` | `int8` / `uint8` | 349.1 MB | 0.74 / 0.29 | 1.00 |

`nuner-zero` and `nuner-zero-span` behave inconsistently with int8: the same
model returns plausible entities for one sentence and none for another at the
default threshold. Do not use those builds when schema correctness matters.

### Models without an upstream `q4f16`

`gliner-biomed-small`, `gliner2-base`, `gliner-x-large` and
`gliner-relex-large` only ship an fp32 graph. The repository includes a
weight-only quantizer that creates a local `q4` build from a cached variant:

```bash
# 1. Create <home>/models/gliner-relex-large@q4 from the cached fp32 graph.
python tools/quantize_onnx.py \
  --model gliner-relex-large \
  --from fp32 \
  --to q4

# 2. Verify hashes and open the ONNX session.
xtk models verify gliner-relex-large --variant q4

# 3. Use it like any other cached variant.
xtk models use gliner-relex-large --variant q4
```

Measured on this machine with block size 32 and symmetric 4-bit weights:

| Model | `fp32` | local `q4` | Size change | Smoke parity |
|---|---|---|---|---|
| `gliner-biomed-small` | 611.3 MB | 463.1 MB | −24% | diabetes/metformin identical |
| `gliner2-base` | 825.4 MB | 532.2 MB | −36% | person/company/city/date identical |
| `gliner-x-large` | 2434.0 MB | 1266.2 MB | −48% | person/company/city identical |
| `gliner-relex-large` | 1869.1 MB | 953.0 MB | −49% | entities and `works_for` relation identical |

Local `q4` builds are intentionally **not** added to `CATALOG`: they are
generated on the user's machine, so there is no pinned download URL that other
users can verify. They live in the cache as `id@q4` and are visible in
`xtk models list`. Treat the smoke parity as a starting point and evaluate the
quantized build on your own schema and documents before switching production
traffic to it.

For a raw graph, without a cached model:

```bash
python tools/quantize_onnx.py model.onnx model-q4.onnx --block-size 32
```

### CPU and runtime notes

- `MatMulNBits` requires a reasonably recent ONNX Runtime. The tested runtime
  here is 1.22.1 with the CPU execution provider.
- Weight-only 4-bit quantization reduces **disk and RAM footprint**, not
  necessarily latency. On CPU, ONNX Runtime dequantizes weights before the
  matmul; the measured `q4f16` latency was close to `fp16` (sometimes slightly
  faster, sometimes slower depending on the sentence and thread count).
- Dynamic `int8` is the fastest option, but it is rejected for quality reasons
  as described above.
- Quantized logits are not numerically identical to the reference. Re-tune
  thresholds on a validation set if your application is sensitive to score
  calibration.
