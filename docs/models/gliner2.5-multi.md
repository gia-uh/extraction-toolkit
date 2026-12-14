# GLiNER 2.5 multi

- **Catalog id:** `gliner2.5-multi`
- **Contract:** `gliner25_boundary`
- **Tasks:** entities, relations, records
- **Records:** `fields` (schema-first)
- **Architecture:** mDeBERTa-v3-base + boundary
- **Parameters:** 287M
- **Languages:** multi
- **Max context:** 512 tokens
- **License:** Apache-2.0 (upstream; local export)

GLiNER 2.5 multi is the generalist schema-aware export used for
entities, relations and schema-first records. It is a **local** `mininvox`
export: it is prepared into the toolkit cache, not downloaded from a public
Hugging Face repository.

## Variants

| Variant | Quantization | Size | Role | Source | Install |
| --- | --- | ---: | --- | --- | --- |
| `fp32` * | fp32 | 1155.7 MB | default | local cache | local preparation |
| `int8` | int8 | 364.0 MB | edge | local cache | local preparation |

`*` marks the default. `xtk models variants gliner2.5-multi` prints the same table from the installed version.

## Reproducibility

### `fp32`

- **Revision:** `local`
- **SHA256:**

| Role | File | SHA256 |
| --- | --- | --- |
| `encoder` | `encoder.onnx` | `ab5f77ea6df6de0c8e5be3038d3bd55bb2dfe28b37dfbd2b1248cf17c6073579` |
| `boundary` | `boundary.onnx` | `131f64aa024ea46a991de880562ffc94c02f8fa7886b8afe03c55d927c9e33e2` |
| `relation_scorer` | `relation_scorer.onnx` | `ef3ff271398f2b8698341446183c736cfdaae7f987b178fb431a5b70ceda2902` |
| `tokenizer` | `tokenizer.json` | `c62446df87ae18ec98b133f8f84fc449a07cc89bbf8ef192a4cb5f9c53777a7a` |
| `config` | `gliner2_config.json` | `96089e65559fbd5d4484063cd165c50522ba65954d9710e3f44459233cb083db` |

- **Verify:** `xtk models verify gliner2.5-multi --variant fp32`

### `int8`

- **Revision:** `local`
- **SHA256:**

| Role | File | SHA256 |
| --- | --- | --- |
| `encoder` | `encoder_int8.onnx` | `ffa7cf5e850092fa06430bf8ea8ddf0f1ed21217ac124b4fab5461f20eb27c40` |
| `boundary` | `boundary.onnx` | `131f64aa024ea46a991de880562ffc94c02f8fa7886b8afe03c55d927c9e33e2` |
| `relation_scorer` | `relation_scorer_int8.onnx` | `51df3675bdbf1b87baa21a5e7976bf7a3d4a9ae680f491f6e9648735112500ad` |
| `tokenizer` | `tokenizer.json` | `c62446df87ae18ec98b133f8f84fc449a07cc89bbf8ef192a4cb5f9c53777a7a` |
| `config` | `gliner2_config.json` | `96089e65559fbd5d4484063cd165c50522ba65954d9710e3f44459233cb083db` |

- **Verify:** `xtk models verify gliner2.5-multi --variant int8`

## Evidence

- Smoke bench: 1/1 case matches for entities and the `works_for` relation
  (`bench/results/2026-12-14-smoke.json`).
- Records bench: **3/3 cases exact**, including the multi-record case where
  fields are associated to the nearest anchor window.
  Result: `bench/results/2026-12-14-records.json`.
- The `int8` edge build produced the same entities and `works_for` relation as
  `fp32` on three smoke texts.
- No general-quality F1 suite for this local export; these are fixed regression
  checks.

These are regression/parity checks, not a general-quality benchmark.
See [Benchmarks](../BENCH.md) and [Variants](../VARIANTS.md).

## Contract notes

The schema is rendered as
`( [P] entities ( [E] label ... ) ) [SEP_TEXT] text`. The boundary graph returns
candidate spans and pair logits; the relation scorer consumes word states and
candidate pairs. Records use the `fields` decoder: every field is a query, and
the adapter groups spans by anchor/cardinality.

## Known limitations

- Local-only: `xtk models download gliner2.5-multi` is rejected; use the
  local preparation script or `xtk models import`.
- `RecordHead` / `record_modes={"head"}` is not in this ONNX export.
- Attributes are not implemented; the adapter rejects them.
- Nested `record` and `list` field values are schema-supported but return
  `None`/`[]` in the current decoder.
- Multi-record grouping is adapter logic, not a model head. It uses anchor
  windows and is covered by the fixed records bench.

## Loading the model

### Library

```python
from extraction_toolkit import Extractor, relation, schema

extractor = Extractor("gliner2.5-multi", variant="fp32")
result = extractor.extract(
    "Alice works at Acme in London.",
    schema(
        entities={"person": "people", "organization": "companies"},
        relations={"works_for": relation("person", "organization")},
    ),
)
print([(e.text, e.label) for e in result.entities])
print([(r.head.text, r.tail.text, r.label) for r in result.relations])
```

### CLI

```bash
# Prepare the local export once (no public download for this model).
uv run python tools/download_local_models.py --only gliner2.5-multi

xtk models variants gliner2.5-multi
xtk models use gliner2.5-multi@fp32
xtk extract --model gliner2.5-multi \
  --text "Alice works at Acme in London." \
  --labels person,organization --json
```

### REST

```json
{
  "model": "gliner2.5-multi@fp32",
  "text": "Alice works at Acme in London.",
  "schema": {
    "entities": {"person": "people", "organization": "companies"},
    "relations": {"works_for": {"head": "person", "tail": "organization"}}
  }
}
```

## Provenance

Local `mininvox` export. The upstream `fastino/gliner2.5-multi-v1` checkpoint
is Apache-2.0. Weights are not bundled, and this export is local-only; see
[Variants and quantization](../VARIANTS.md) for local preparation and the
distinction between catalog and cached-only builds.
