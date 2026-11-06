# Changelog

All notable changes to this project are documented here.

## [0.1.0] - 2026-11-06

### Added

- Initial scaffold: project metadata, package layout, CI, docs and tests.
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
