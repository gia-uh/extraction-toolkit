# Roadmap

The runtime catalog is empty until an export passes the gate. This page is the
only place for models that are still being researched, exported or verified.

## v1 target families

| Family | Tasks | Contract / decoder | Status |
|---|---|---|---|
| GLiNER 2.5 | entities, relations, records | `gliner25_boundary` + `relation_scorer`; `record_modes={"fields"}` | adapter implemented; catalog entry pending verification |
| GLiNER v2.1 | entities | `gliner_span` | adapter implemented; catalog entry pending verification |
| NuNER Zero | entities | `nuner_zero` | adapter implemented; catalog entry pending verification |
| GLiFormer | entities, relations, records | `gliformer`; `record_modes={"head"}` | I/O inspected; adapter pending F2 |
| GLiNER-relex | entities, relations | `gliner_relex` | I/O inspected; pending F2 |

## v1.1

- GLiNER-X, GLiNER PII, GLiNER multi-task, Wikineural, JobBERT, multilingual PII,
  Medical-NER and `supervised_token`.
- Export and verify the GLiNER 2.5 `RecordHead` for `record_modes={"head"}`.

## v2

- Entity linking (`EntityLinking`, `links()`, `Link`) only if a verified ONNX
  linker exists.
- GLiREL if an ONNX export lands.
- ReLiK only with a complete ONNX retriever + reader + index path.

## Excluded

Classification (GLiClass, GLiGuard, GLiNER2.5-Decide), generative extractors
(NuExtract, UniNER, GoLLIE, InstructUIE, REBEL), and any model without a verified
ONNX export. Classification belongs to `decision-toolkit` or the consuming app.
