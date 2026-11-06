# extraction-toolkit

Local-first toolkit for **encoder-only ONNX extractors**: models that receive text
and a schema and return entities, relations or schema-first records with offsets
and scores.

One ONNX engine, one adapter per model contract, a curated catalog, a local model
store, and three surfaces: library, CLI (`xtk`) and REST. CPU-first. No Torch in
the runtime.

> **Status:** scaffold. The core types, facade, store, CLI and wire contracts are
> in place; the first real adapters (`gliner_span`, `gliner25_boundary`,
> `gliformer`, ...) are the next implementation phase. The catalog is empty until
> an ONNX export passes the verification gate.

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

```python
from extraction_toolkit import Extractor, entities, schema

ext = Extractor("gliner2.5-multi")  # after the model is in the catalog and cache
result = ext.extract(
    "Apple CEO Tim Cook announced iPhone 15 in Cupertino.",
    schema(entities={"person": "names of people", "company": "companies"}),
)
for entity in result.entities:
    print(entity.label, entity.text, entity.start, entity.end, entity.score)
```

The scaffold ships a deterministic `FakeAdapter` for tests and for exercising the
core without downloading a model:

```python
from extraction_toolkit import Extractor, schema, entities
from extraction_toolkit.adapters.fake import FakeAdapter

ext = Extractor(adapter=FakeAdapter())
result = ext.extract("Ada works at Acme.", schema(entities={"person": "people"}))
```

## Structure

```
src/extraction_toolkit/
  extractor.py      facade: resolve, lifecycle, capability gate, orchestration
  schema.py         field(), record(), entities(), relations(), records(), schema()
  results.py        Entity, Relation, Record, Extraction, Usage
  catalog.py        CatalogModel, Variant, GraphSpec, Capabilities, ModelInfo
  models.py         ModelStore: download / cache / verify / import / use
  config.py         toolkit home and config.json
  registry.py       lazy multi-model registry for REST
  engine/           the one ONNX runtime
  tasks/            entity / relation / record frontends
  adapters/         contract adapters (one class per contract)
  record_decoders/  record decoders: fields and head
  contracts/        Pydantic wire models and pure mappings
  cli.py            xtk
  server.py         POST /v1/extract and metadata endpoints
```

See [Core API](docs/CORE.md), [Records](docs/RECORDS.md) and
[Roadmap](docs/ROADMAP.md) for the design and phases.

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

## Repository

Hosted at <https://github.matcom.uh.cu/gia-uh/extraction-toolkit>.

## License

MIT. See `LICENSE`.
