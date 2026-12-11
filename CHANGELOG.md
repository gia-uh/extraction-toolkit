# Changelog

All notable changes to this project are documented here.

## [0.1.0] - 2026-11-06

### Added

- Initial scaffold: project metadata, package layout, CI, docs and tests.
- `SchemaExtractor`/task protocols, `TaskResult`, per-export capabilities and
  an `ExtractionService` planner.
- Hierarchical record schema, span attributes, JSON Schema/Pydantic import and
  per-task thresholds.
- Working `gliner25_boundary` adapter (entities, relations, records) against the
  verified local GLiNER 2.5 export.
- Working `gliner_span` adapter (GLiNER 2.1) and `nuner_zero` adapter (NuNER
  Zero / NuNER Zero-span).
- Catalog entries and pinned variants for GLiNER 2.5, GLiNER 2.1 and NuNER
  Zero / span.
- REST extraction metrics and a uniform validation-error envelope.
- Core types: `ExtractionSchema`, `Entity`, `Relation`, `Record`, `Extraction`,
  `Usage`.
- `Extractor` facade with lazy loading, capability validation, lifecycle,
  batch/async wrappers and custom ONNX entry point.
- `CatalogModel` / `Variant` / `GraphSpec` / `Capabilities` metadata.
- `ModelStore` and `Config` with the per-variant cache layout.
- `OnnxEngine` with role-based sessions and tokenizer loading.
- `FakeAdapter` for fast contract tests.
- `xtk` CLI skeleton and `POST /v1/extract` REST projection.
- Contract models for the v1 extraction wire format.
- Planned adapter modules and record decoder placeholders.
