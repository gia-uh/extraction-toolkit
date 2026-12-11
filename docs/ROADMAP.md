# Roadmap

The runtime catalog contains only verified exports. This page lists the models
that are still being researched, exported or implemented.

## v1 target families

| Family | Tasks | Contract / decoder | Status |
|---|---|---|---|
| GLiNER 2.5 | entities, relations, records | `gliner25_boundary` + `relation_scorer`; `record_modes={"fields"}` | catalogued |
| GLiNER v2.1 | entities | `gliner_span` | catalogued |
| NuNER Zero | entities | `nuner_zero` | catalogued |
| GLiFormer | entities, relations, records | `gliformer`; `record_modes={"head"}` | excluded: current ONNX is not self-contained |
| GLiNER-relex | entities, relations | `gliner_relex` | catalogued with self-contained large ONNX |

## v1.1

- GLiNER multi-task, Wikineural, JobBERT, Medical-NER and `supervised_token`.
- GLiNER-X, GLiNER PII and GLiNER2 are already catalogued with their verified
  variants.
- Export and verify the GLiNER 2.5 `RecordHead` for `record_modes={"head"}`.

### Quantization

- Catalogued `q4f16` edge variants for GLiNER 2.1, NuNER Zero / span and PII
  multi after measuring gold-set parity.
- Added `tools/quantize_onnx.py` to create local `q4` builds for BioMed,
  GLiNER2 base, GLiNER-X large and GLiNER-relex large.
- Dynamic `int8` / `uint8` builds are rejected: they are fast but lose too much
  recall on these models.

## v2

- Entity linking (`EntityLinking`, `links()`, `Link`) only if a verified ONNX
  linker exists.
- GLiREL if an ONNX export lands.
- ReLiK only with a complete ONNX retriever + reader + index path.

## Excluded

Classification (GLiClass, GLiGuard, GLiNER2.5-Decide), generative extractors
(NuExtract, UniNER, GoLLIE, InstructUIE, REBEL), and any model without a verified
ONNX export. Classification belongs to `decision-toolkit` or the consuming app.
