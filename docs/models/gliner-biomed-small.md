# GLiNER-BioMed small

- **Catalog id:** `gliner-biomed-small`
- **Contract:** `gliner_biomed`
- **Tasks:** entities
- **Records:** not supported
- **Architecture:** DeBERTa-v3-small + span grid
- **Parameters:** ~140M
- **Languages:** en
- **Max context:** 2048 tokens
- **License:** Apache-2.0

GLiNER-BioMed small is a biomedical zero-shot entity model
using the shared GLiNER span graph. It is the smallest catalogued biomedical
alternative.

## Variants

| Variant | Quantization | Size | Role | Source | Install |
| --- | --- | ---: | --- | --- | --- |
| `fp32` * | fp32 | 611.3 MB | default | `rahulrajsonu/medisync-gliner-biomed-small-onnx` | `xtk models download gliner-biomed-small --variant fp32` |

`*` marks the default. `xtk models variants gliner-biomed-small` prints the same table from the installed version.

## Reproducibility

### `fp32`

- **Revision:** `c86760871aee072c4712f914752207d90dd528fa`
- **SHA256:**

| Role | File | SHA256 |
| --- | --- | --- |
| `model` | `model.onnx` | `24bfd80ed82624146f53bd8f4fda11ea37c9d9af0816c3e1b1b4860531a85a9d` |
| `tokenizer` | `tokenizer.json` | `e5bc31c9671429c7ce84162ac3d47648518a2338089daa1280f9d411cf336213` |
| `gliner_config` | `gliner_config.json` | `e6e5c1cdd0b7044926ea5d78407b7bf50ad9e6e2252f0abe6bc842eb97396936` |

- **Verify:** `xtk models verify gliner-biomed-small --variant fp32`

## Evidence

- Integration smoke test: `diabetes` → disease and `metformin` →
  drug, both above threshold `0.5`.
- A local `q4` build generated with `tools/quantize_onnx.py` produced the same
  entities on two biomedical sentences; it is **not catalogued** because there
  is no public pinned download for it.
- No gold F1 suite yet.

The fixed smoke suite in `bench/results/2026-12-14-smoke.json` matches 1/1 for this model. These are
regression/parity checks, not a general-quality benchmark.
See [Benchmarks](../BENCH.md) and [Variants](../VARIANTS.md).

## Contract notes

The export is a fused span-grid graph compatible with the
`gliner_span` decoder. It uses the same word splitting, span grid, sigmoid
scores and overlap suppression as GLiNER 2.1.

## Known limitations

- English-only.
- No relations, records or attributes.
- Max context is 2048 tokens.
- No public quantized variant; only the local `q4` tool path.
- Biomedical labels are caller-defined; validate on your ontology.

## Loading the model

### Library

```python
from extraction_toolkit import Extractor, schema

extractor = Extractor("gliner-biomed-small")  # fp32 default
result = extractor.extract(
    "Patient has diabetes and takes metformin.",
    schema(entities={"disease": "diseases", "drug": "drugs"}),
)
print([(e.text, e.label, round(e.score, 3)) for e in result.entities])
```

### CLI

```bash
xtk models download gliner-biomed-small --variant fp32
xtk models use gliner-biomed-small --variant fp32
xtk extract --model gliner-biomed-small \
  --text "Patient has diabetes and takes metformin." \
  --labels disease,drug --json
```

### REST

```json
{
  "model": "gliner-biomed-small@fp32",
  "text": "Patient has diabetes and takes metformin.",
  "schema": {"entities": {"disease": "diseases", "drug": "drugs"}}
}
```

## Provenance

ONNX export from
`rahulrajsonu/medisync-gliner-biomed-small-onnx`, which declares
Apache-2.0. The base biomedical checkpoint (`Ihor/gliner-biomed-small-v1.0`)
is also Apache-2.0. Weights are not bundled.
