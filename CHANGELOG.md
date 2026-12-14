# Changelog

All notable changes to this project are documented here.

## [0.1.0] - 2026-12-14

### Added

- Initial scaffold: project metadata, package layout, CI, docs and tests.
- `SchemaExtractor`/task protocols, `TaskResult`, per-export capabilities and
  an `ExtractionService` planner.
- Hierarchical record schema, span attributes, JSON Schema/Pydantic import and
  per-task thresholds.
- Working `gliner25_boundary` adapter (entities, relations, records) against the
  verified local GLiNER 2.5 export.
- Working `gliner_span` adapter (GLiNER 2.1, BioMed, PII, GLiNER-X), `gliner2_span`
  (GLiNER2), `nuner_zero` (NuNER Zero / span) and `gliner_relex` (self-contained
  GLiNER-relex large).
- Catalog entries and pinned variants for GLiNER 2.5, GLiNER 2.1, NuNER
  Zero / span, BioMed, PII, GLiNER2, GLiNER-X and GLiNER-relex large.
- Measured `q4f16` variants for GLiNER 2.1, NuNER Zero / span and PII multi,
  now the catalog defaults; `fp16` remains the quality reference.
- Measured `q8emb4` PII edge build (293 MB) and parity metadata for all
  quantized variants; upstream dynamic `int8` / `uint8` builds remain rejected.
- Complete model cards for all nine catalogued models, with variants, sizes,
  roles, revisions, per-file SHA256, measured evidence, limitations and
  validated library/CLI/REST examples.
- End-to-end CLI examples (`examples/cli.sh`, schemas and JSONL batch), with
  reference validation in CI and an opt-in integration execution against
  cached models.
- Reproducible bench suites for smoke, records, quantization and PII, a parity/
  latency runner, six versioned JSON results, and model-card evidence updated
  to the fixed suites.
- Fixed multi-record `fields` association using anchor windows; the records
  bench now passes 3/3 exact cases.
- Added a licensing/provenance guide: model weights are not bundled, ONNX
  conversions without a license card inherit the upstream checkpoint terms,
  and GLiNER-X large is explicitly marked CC BY-NC-SA 4.0 (non-commercial).
- Variant-first CLI: `models list` prints one row per variant with default,
  current and cached markers; `models variants` includes aliases, parity and
  exact commands; `models use` accepts `id@variant`.
- REST exposes variant aliases, `cached_variants`, `current_variant` and
  `current_alias`; catalog defaults are validated to be unique.
- `tools/quantize_onnx.py` for local weight-only `q4` builds of models without
  an upstream quantized export, and `xtk models import --variant` to register
  them in the cache.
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
- GLiFormer remains excluded: its current ONNX heads are not self-contained
  (they require label/parent embeddings that the export does not provide).
