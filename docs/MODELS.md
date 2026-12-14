# Models and the cache

## Catalog gate

A model enters `CATALOG` only when:

1. its ONNX graphs exist;
2. the I/O has been inspected (names, shapes, dtypes, tokenizer);
3. a real smoke test produces finite, conforming outputs;
4. its revision and SHA256 are pinned.

Models that are researched but not verified live in [Roadmap](ROADMAP.md), not in
the runtime catalog. `Extractor("...")` never sees a `pending` model.

## Runnable today

| Model | Contract | Tasks | Variants |
|---|---|---|---|
| [`gliner2.5-multi`](models/gliner2.5-multi.md) | `gliner25_boundary` | entities, relations, records | `fp32` (default), `int8` (edge, local) |
| [`gliner2.1-multi`](models/gliner2.1-multi.md) | `gliner_span` | entities | `q4f16` (default), `fp16` (quality) |
| [`nuner-zero`](models/nuner-zero.md) | `nuner_zero` | entities | `q4f16` (default), `fp16` (quality) |
| [`nuner-zero-span`](models/nuner-zero-span.md) | `nuner_zero` | entities | `q4f16` (default), `fp16` (quality) |
| [`gliner-biomed-small`](models/gliner-biomed-small.md) | `gliner_biomed` | entities | `fp32` |
| [`gliner-pii-multi`](models/gliner-pii-multi.md) | `gliner_pii` | entities | `q4f16` (default), `fp16` (quality), `q8emb4` (edge) |
| [`gliner2-base`](models/gliner2-base.md) | `gliner2_span` | entities | `fp32` |
| [`gliner-x-large`](models/gliner-x-large.md) | `gliner_span` | entities | `fp32` |
| [`gliner-relex-large`](models/gliner-relex-large.md) | `gliner_relex` | entities, relations | `fp32` |

GLiFormer remains in the [Roadmap](ROADMAP.md) only as a candidate; the current
export is not self-contained and therefore is not catalogued.

`extraction-toolkit` is an aggregator: the code is MIT and the weights are not
bundled. The selected model dictates commercial use. **GLiNER-X large is
non-commercial (CC BY-NC-SA 4.0)**; Apache-2.0/MIT models do not carry that
restriction. See [Licensing and provenance](LICENSES.md) for the per-model table
and the caveats around ONNX conversions.

The `q4f16` builds are the measured default for GLiNER 2.1, NuNER Zero / span
and PII multi. The PII `q8emb4` build is the smallest edge option. The faster
upstream `int8` / `uint8` builds are intentionally not catalogued because they
lose too much recall. See [Variants and quantization](VARIANTS.md) for the size
table and [Benchmarks](BENCH.md) for the fixed-suite parity and latency
results. The local `q4` generator is documented in VARIANTS.

## Cache layout

```
~/.local/share/extraction-toolkit/
  config.json
  models/
    gliner2.1-multi@q4f16/
      model.json
      onnx/model_q4f16.onnx
      tokenizer.json
      config.json
      gliner_config.json
```

`model.json` records the repo, revision, role -> file map, hashes, contract and
the capabilities of that export. Capabilities live on the variant/export because
two variants of the same model can use different architectures or record
decoders.
Downloads are atomic: a failed download never appears as a usable cache entry.

## Local preparation script

```bash
uv run python tools/download_local_models.py
```

It downloads the catalog variants (including `q4f16` and `q8emb4`) into the cache, writes a
`model.json` per variant and records hashes in `models.local.json`. It never
adds a model to `CATALOG`.

## Commands

```bash
xtk models list
xtk models variants gliner2.1-multi
xtk models download gliner2.1-multi --variant q4f16
xtk models use gliner2.1-multi --variant q4f16
xtk models use gliner2.1-multi@q4f16
xtk models current
xtk models verify gliner2.1-multi --variant q4f16
xtk models delete gliner2.1-multi --variant q4f16
```

`xtk models download` is the only command that uses the network.
`xtk models list` also shows cached models that are not yet in the catalog
(`--json` exposes them under `cached_models`), so local preparation work is
visible without pretending the model is runnable.

## Custom models

```bash
xtk models import ./my-model --name my-model --adapter gliner_span \
  --files encoder=encoder.onnx --files tokenizer=tokenizer.json
```

The toolkit never reads the HuggingFace cache.
