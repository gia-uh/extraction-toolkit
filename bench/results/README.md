# Bench results

Versioned JSON reports produced by `bench/run.py`. Each report includes the
suite path, environment, aggregate metrics, per-case expected/actual payloads
and latency samples.

| File | Contents |
|---|---|
| `2026-12-14-smoke.json` | One case per catalog model |
| `2026-12-14-records.json` | GLiNER 2.5 `fields` records, including the known multi-record association issue |
| `2026-12-14-quant-gliner2.1-multi.json` | `q4f16` vs `fp16` |
| `2026-12-14-quant-nuner-zero.json` | `q4f16` vs `fp16` |
| `2026-12-14-quant-nuner-zero-span.json` | `q4f16` vs `fp16` |
| `2026-12-14-quant-pii.json` | `q4f16`, `fp16`, `q8emb4`, rejected `int8` |

Regenerate from the repository root with `uv run python bench/run.py` and the
exact command in [Benchmarks](../../docs/BENCH.md). Do not edit results by hand.
