# extraction-toolkit

Local-first toolkit for **encoder-only ONNX extractors**: models that receive text
and a schema and return entities, relations or schema-first records with offsets
and scores.

One ONNX engine, one adapter per model contract, a curated catalog, a local model
store, and three surfaces: library, CLI (`xtk`) and REST. CPU-first. No Torch in
the runtime.

> **Status:** v0.1 (alpha). Working `gliner25_boundary`, `gliner_span`,
> `gliner2_span`, `nuner_zero` and `gliner_relex` adapters. The catalog exposes
> nine verified models in fifteen variants: GLiNER 2.5, GLiNER 2.1, NuNER
> Zero / span, BioMed small, PII multi, GLiNER2 base, GLiNER-X large and
> GLiNER-relex large. GLiNER 2.1, NuNER Zero / span and PII multi default to
> the measured `q4f16` build; PII also has a `q8emb4` edge build (see
> [Variants](https://github.matcom.uh.cu/gia-uh/extraction-toolkit/blob/main/docs/VARIANTS.md)).
> GLiFormer is excluded until a self-contained ONNX export exists.

## Install

```bash
uv sync --all-extras
uv run xtk --help
```

For a minimal runtime:

```bash
pip install "extraction-toolkit[onnx]"
```

## Quickstart

```bash
pip install "extraction-toolkit[onnx]"
xtk models download gliner2.1-multi --variant q4f16
```

```python
from extraction_toolkit import Extractor, schema

ext = Extractor("gliner2.1-multi")  # q4f16 default; fp16 stays available
result = ext.extract(
    "Apple CEO Tim Cook announced iPhone 15 in Cupertino.",
    schema(entities={"person": "names of people", "company": "companies"}),
)
for entity in result.entities:
    print(entity.label, entity.text, entity.start, entity.end, entity.score)
```

The package includes a deterministic `FakeAdapter` for tests and for exercising the
core without downloading a model:

```python
from extraction_toolkit import Extractor, schema, entities
from extraction_toolkit.adapters.fake import FakeAdapter

ext = Extractor(adapter=FakeAdapter())
result = ext.extract("Ada works at Acme.", schema(entities={"person": "people"}))
```

## Local model preparation

The catalog variants, including the measured `q4f16` and `q8emb4` builds, can be
populated into the toolkit cache with:

```bash
uv run python tools/download_local_models.py
uv run xtk models list --json
```

The script downloads only the declared graphs/tokenizers, writes a `model.json`
per variant with role maps and SHA256, and records the result in
`models.local.json`. GLiNER 2.5 comes from the local `mininvox` export; the other
families come from pinned HuggingFace ONNX repos.

Models are downloaded but **not** added to `CATALOG` until their adapter and I/O
are verified. `xtk models list` shows them as `cached`.

## Structure

```
src/extraction_toolkit/
  extractor.py      public facade
  runtime.py        resolve / load / warmup / close
  service.py        capability validation, plan, dispatch, result assembly
  options.py        per-task thresholds and execution options
  schema.py         schema IR: entities, relations, records, attributes
  results.py        Entity, Relation, Record, Attribute, TaskResult, Extraction
  catalog.py        CatalogModel, Variant, GraphSpec, Capabilities, ModelInfo
  models.py         ModelStore: download / cache / verify / import / use
  config.py         toolkit home and config.json
  registry.py       lazy multi-model registry for REST
  engine/           the one ONNX runtime
  adapters/         protocols, registry and decoder helpers
  contracts/        Pydantic wire models and pure mappings
  cli.py            xtk
  server.py         POST /v1/extract and metadata endpoints
```

See [Core API](https://github.matcom.uh.cu/gia-uh/extraction-toolkit/blob/main/docs/CORE.md),
[Records](https://github.matcom.uh.cu/gia-uh/extraction-toolkit/blob/main/docs/RECORDS.md) and
[Roadmap](https://github.matcom.uh.cu/gia-uh/extraction-toolkit/blob/main/docs/ROADMAP.md)
for the design and phases.

## Development

```bash
uv sync --all-extras
uv run ruff check src tests bench
uv run pytest -q
uv run xtk --version
```

Integration tests load real ONNX models and are opt-in:

```bash
uv run pytest -m integration
```

For an end-to-end CLI run (catalog, variants, entities, relations, batch and
records), see [`examples/cli.sh`](https://github.matcom.uh.cu/gia-uh/extraction-toolkit/blob/main/examples/cli.sh)
and [Examples](https://github.matcom.uh.cu/gia-uh/extraction-toolkit/blob/main/docs/EXAMPLES.md).

## Repository

Hosted at <https://github.matcom.uh.cu/gia-uh/extraction-toolkit>.

## License

`extraction-toolkit` is an **aggregator**: it ships the runtime, adapters,
catalog metadata and selection, not model weights. The toolkit code is MIT; the
license of the selected model governs the extraction output and any commercial
use.

Model weights are downloaded separately and keep their upstream licenses.
**GLiNER-X large is CC BY-NC-SA 4.0 (non-commercial)**: it remains catalogued
and is usable for non-commercial work; a commercial deployment should choose an
Apache-2.0/MIT model or obtain permission from the upstream rights holder.
Apache-2.0/MIT models do not carry that restriction. The PII and other ONNX conversions may have no explicit license
card, so the upstream checkpoint license applies. See
[Licensing and provenance](https://github.matcom.uh.cu/gia-uh/extraction-toolkit/blob/main/docs/LICENSES.md)
before redistributing or using a model commercially.
