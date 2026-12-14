# Model cards

Each card records the adapter contract, variants, pinned revisions, SHA256,
measured evidence, limitations and the exact library/CLI/REST examples. A model
is runnable only when it is in `CATALOG`; cards for excluded or planned models
are marked as such.

| Model | Contract | Tasks | Variants (default *) | Bench | Status |
|---|---|---|---|---|---|
| [GLiNER 2.5 multi](gliner2.5-multi.md) | `gliner25_boundary` | E, R, Rec (`fields`) | `fp32`* 1155.7 MB; `int8` 364.0 MB | smoke 1/1; records 3/3 exact | catalogued, local-only |
| [GLiNER 2.1 multi](gliner2.1-multi.md) | `gliner_span` | E | `q4f16`* 471.8 MB; `fp16` 600.4 MB | quant F1 0.857 vs 0.842 | catalogued |
| [NuNER Zero](nuner-zero.md) | `nuner_zero` | E | `q4f16`* 551.4 MB; `fp16` 912.4 MB | quant 2/2 | catalogued |
| [NuNER Zero span](nuner-zero-span.md) | `nuner_zero` | E | `q4f16`* 551.4 MB; `fp16` 912.4 MB | quant 2/2 | catalogued |
| [GLiNER-BioMed small](gliner-biomed-small.md) | `gliner_biomed` | E | `fp32`* 611.3 MB | smoke 1/1 | catalogued |
| [GLiNER PII multi](gliner-pii-multi.md) | `gliner_pii` | E | `q4f16`* 471.8 MB; `fp16` 579.7 MB; `q8emb4` 293.0 MB | PII 13/15, F1 0.926 | catalogued |
| [GLiNER2 base](gliner2-base.md) | `gliner2_span` | E | `fp32`* 825.4 MB | smoke 1/1 | catalogued |
| [GLiNER-X large](gliner-x-large.md) | `gliner_span` | E | `fp32`* 2434.0 MB | smoke 1/1 | catalogued; non-commercial use supported |
| [GLiNER-relex large](gliner-relex-large.md) | `gliner_relex` | E, R | `fp32`* 1869.1 MB | smoke 1/1 | catalogued |
| [GLiFormer](gliformer.md) | `gliformer` | E, R, Rec (`head`) | — | excluded: ONNX not self-contained |
| [Supervised token](supervised.md) | `supervised_token` | E | — | v1.1, adapter pending |

Bench evidence is reproducible from [Benchmarks](../BENCH.md) and the JSON files
in `bench/results/`. This toolkit is an aggregator: model weights are not
bundled, and the selected model dictates commercial use. **GLiNER-X large is
non-commercial**; some ONNX conversions have no explicit license card. See
[Licensing and provenance](../LICENSES.md). The catalog and cache are different things: local `q4` variants created with
`tools/quantize_onnx.py` are visible in `xtk models list` but are not catalog
variants and have no public pinned download. See
[Variants and quantization](../VARIANTS.md).
