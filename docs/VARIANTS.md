# Variants and quantization

A **variant** is one downloadable build of a model. It owns its graphs, files,
hashes, revision, size and measured parity.

```python
Variant(
    name="q4f16",
    repo="org/model-onnx",
    graphs=(
        GraphSpec(role="encoder", file="encoder.onnx", sha256="..."),
        GraphSpec(role="boundary", file="boundary.onnx", sha256="..."),
        GraphSpec(role="tokenizer", file="tokenizer.json", sha256="..."),
    ),
    quant="q4f16",
    size_mb=471.8,
    role="default",
    revision="...",
)
```

## Roles

| Role | Meaning |
|---|---|
| `default` | recommended build; used when no variant is requested |
| `quality` | reference build for maximum fidelity or audit (`fp32`/`fp16`) |
| `edge` | smaller build for constrained hardware, with a documented trade-off |

Every catalog model has **exactly one** `default` variant. `default_variant`
never falls back silently to the first variant: a missing or duplicate default
fails when the catalog is loaded.

## Selection

The same policy is used by the library, CLI and REST:

1. an explicit variant (`Extractor(..., variant=...)`, `--variant`, or the REST
   alias `id@variant`);
2. the persisted selection (`xtk models use <id> --variant <name>`);
3. the catalog `default` marked with `*`.

`xtk models current` prints the selected alias:

```bash
xtk models current
# gliner2.1-multi@q4f16
```

`xtk models use` accepts both forms:

```bash
xtk models use gliner2.1-multi --variant q4f16
xtk models use gliner2.1-multi@q4f16
```

Downloading a variant never changes the selection.

## Aliases

CLI and REST accept the standard `id@variant` form:

```
gliner2.1-multi@q4f16
```

An unknown alias fails with the list of available variants. The REST `variant`
field is a local extension kept for compatibility; the canonical REST selector
is the model alias:

```json
{
  "model": "gliner2.1-multi@q4f16",
  "text": "Steve Jobs founded Apple Inc. in Cupertino.",
  "schema": {"entities": {"person": "people", "company": "companies"}}
}
```

## Inspect the catalog

```bash
xtk models list
# one row per variant: * default, ★ current, ✓ cached
xtk models variants gliner2.1-multi
# alias, quantization, role, size, parity and exact commands
xtk models variants gliner2.1-multi --json
```

`xtk models list --json` includes, for every model, all `variants`,
`cached_variants`, `default_variant`, `current` and `current_variant`. It also
lists local cached variants such as a generated `q4` build.

## Quantized variants

Quantization is useful on CPU-only hosts, but not every quantized graph keeps
the extraction quality of its reference build. The catalog only exposes
quantized variants that were measured against a small schema-extraction gold
set. This toolkit is an aggregator: the code is MIT, weights are not bundled,
and the selected model dictates commercial use. See
[Licensing and provenance](LICENSES.md). **GLiNER-X large is non-commercial.**

### Supported: `q4f16`

`q4f16` is weight-only 4-bit quantization (`MatMulNBits`, block size 32) with
fp16 activations. It is the default for the three families where it was
measured:

| Model | Reference | `q4f16` | Size change | Bench F1, `fp16 → q4f16` |
|---|---|---|---|---|
| `gliner2.1-multi` | `fp16` 600.4 MB | 471.8 MB | −21% | 0.842 → **0.857** |
| `nuner-zero` | `fp16` 912.4 MB | 551.4 MB | −40% | 1.00 → **1.00** |
| `nuner-zero-span` | `fp16` 912.4 MB | 551.4 MB | −40% | 1.00 → **1.00** |
| `gliner-pii-multi` | `fp16` 579.7 MB | 471.8 MB | −19% | 0.926 → **0.926** |

The F1 numbers come from the fixed JSONL suites under `bench/suites/`, not a
general benchmark. On `gliner2.1-multi`, `q4f16` matches 1/3 cases exactly vs
0/3 for `fp16`; the extra recall is real but modest. `nuner-zero` and
`nuner-zero-span` match 2/2 in their quantization suites. PII matches 13/15 for
both builds. Results are versioned in
[`bench/results/`](https://github.matcom.uh.cu/gia-uh/extraction-toolkit/tree/main/bench/results)
and linked from the model cards.

The `fp16` build remains available as the `quality` reference.

### Supported: `q8emb4` for PII

`gliner-pii-multi` also has a community `q8emb4` build: 8-bit
`MatMulNBits` weights plus a 4-bit embedding table (`GatherBlockQuantized`).
It is the smallest catalogued build at 293.0 MB and is marked `edge`.

On a 15-case PII suite it matched `fp16` exactly (F1 0.926, precision 0.926,
recall 0.926, 13/15 exact cases). `q4f16` and `fp16` have the same F1 on that
suite; `q8emb4` is `edge` because it is a community conversion with a smaller
upstream sample (33/41 vs 35/41) and a newer runtime requirement, not because
this bench shows a regression. Validate it on your own data before redaction.

### Rejected: dynamic `int8` and `uint8`

The upstream repositories also publish `model_int8.onnx`,
`model_quantized.onnx` and `model_uint8.onnx`. They are much faster on CPU
(about 6–7× in our smoke runs) but they use dynamic activation quantization,
which breaks the scoring behaviour of these small GLiNER heads. They are
**not** catalogued:

| Model | Variant | Size | Gold F1 | Reference F1 |
|---|---|---|---|---|
| `gliner2.1-multi` | `int8` / `uint8` | 349.1 MB | 0.25 / 0.32* | 0.842 |
| `gliner-pii-multi` | `int8` / `uint8` | 349.1 MB | 0.486 / 0.29 | 0.926 |

\* The `int8`/`uint8` values for GLiNER 2.1 come from an earlier small sweep;
the PII `int8` value is from the fixed 15-case bench. `nuner-zero` and
`nuner-zero-span` behave inconsistently with int8: the same model returns
plausible entities for one sentence and none for another at the default
threshold. Do not use those builds when schema correctness matters.

### GLiNER 2.5

The catalog entry is the local `mininvox` export with `fp32` (default) and
`int8` (edge). The int8 build was checked for entity and relation smoke parity
but is not a `quality` reference.

Public GLiNER 2.5 quantizations such as `florian-h05` `int4` and `arlenecc`
`int8` use an `encoder + boundary + classifier` layout, not our
`encoder + boundary + relation_scorer` contract. They are not catalogued
without a separate adapter and verification.

### Models without an upstream compatible quantization

`gliner-biomed-small`, `gliner2-base`, `gliner-x-large` and
`gliner-relex-large` only ship a compatible `fp32` graph. The repository
includes a weight-only quantizer that creates a local `q4` build from a cached
variant:

```bash
# 1. Create <home>/models/gliner-relex-large@q4 from the cached fp32 graph.
python tools/quantize_onnx.py \
  --model gliner-relex-large \
  --from fp32 \
  --to q4

# 2. Verify hashes and open the ONNX session.
xtk models verify gliner-relex-large --variant q4

# 3. Use it like any other cached variant.
xtk models use gliner-relex-large@q4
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
- `q8emb4` uses `GatherBlockQuantized`; the upstream model card recommends a
  newer runtime (≥1.31). It loaded here with 1.22.1, but pin and test the
  runtime version you deploy.
- Weight-only quantization reduces **disk and RAM footprint**, not necessarily
  latency. On CPU, ONNX Runtime dequantizes weights before the matmul; measured
  `q4f16` latency was close to `fp16`.
- Quantized logits are not numerically identical to the reference. Re-tune
  thresholds on a validation set if your application is sensitive to score
  calibration.
