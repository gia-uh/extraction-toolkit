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
| `gliner2.5-multi` | `gliner25_boundary` | entities, relations, records | `fp32` (default), `int8` (edge, local) |
| `gliner2.1-multi` | `gliner_span` | entities | `q4f16` (default), `fp16` (quality) |
| `nuner-zero` | `nuner_zero` | entities | `q4f16` (default), `fp16` (quality) |
| `nuner-zero-span` | `nuner_zero` | entities | `q4f16` (default), `fp16` (quality) |
| `gliner-biomed-small` | `gliner_biomed` | entities | `fp32` |
| `gliner-pii-multi` | `gliner_pii` | entities | `q4f16` (default), `fp16` (quality), `q8emb4` (edge) |
| `gliner2-base` | `gliner2_span` | entities | `fp32` |
| `gliner-x-large` | `gliner_span` | entities | `fp32` |
| `gliner-relex-large` | `gliner_relex` | entities, relations | `fp32` |

GLiFormer remains in the [Roadmap](ROADMAP.md) only as a candidate; the current
export is not self-contained and therefore is not catalogued.

The `q4f16` builds are the measured default for GLiNER 2.1, NuNER Zero / span
and PII multi. The PII `q8emb4` build is the smallest edge option. The faster
upstream `int8` / `uint8` builds are intentionally not catalogued because they
lose too much recall. See [Variants and quantization](VARIANTS.md) for the size
and parity table, and for creating a local `q4` build of the models that only
ship fp32.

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
