# extraction-toolkit

Local-first toolkit for **encoder-only ONNX extractors**. Give a model a text and
a schema; get entities, relations or schema-first records with offsets and
scores.

- One engine: ONNX Runtime, CPU-first.
- One adapter per model contract, not per checkpoint.
- A catalog of verified exports only.
- An aggregator: the toolkit code is MIT; the selected model's license governs
  commercial use.
- Library, CLI (`xtk`) and REST (`/v1/extract`) as projections of the same core.
- No Torch in the runtime. No classifier, no routing, no generated text.

## Status

This repository is the **v0.1 implementation** of the schema-first contract. The
core types, facade, store, CLI, REST contract, tests and five real adapters are
in place. The catalog exposes nine verified models in fifteen variants; planned models live in
[Roadmap](ROADMAP.md).

## Start here

- [Quickstart](QUICKSTART.md)
- [Installation](INSTALLATION.md)
- [Models and the cache](MODELS.md)
- [Licensing and provenance](LICENSES.md)
- [Model cards](models/README.md)
- [Examples](EXAMPLES.md) and [Recipes](RECIPES.md)
- [Library guide](LIBRARY.md)
- [Records](RECORDS.md)
- [CLI](CLI.md) and [REST](REST.md)

## The two record decoders

Every record extraction is schema-first. The difference is the decoder:

| Decoder | What the model returns | Who assembles the record |
|---|---|---|
| `fields` | one span per schema field | the adapter |
| `head` | record-level output from a graph head | the model; the adapter translates it |

“Head” does not mean “without schema”. See [Records](RECORDS.md).

## Repository

<https://github.matcom.uh.cu/gia-uh/extraction-toolkit>
