# Benchmarks

Reproducible latency and parity harness. Models must already be cached; the
harness never downloads.

## Layout

```
bench/
  run.py                    # parity + latency runner
  load.py                   # cold load / warmup
  suites/
    smoke.jsonl             # one case per catalog model
    records.jsonl           # schema-first records
    quantization.jsonl      # GLiNER 2.1 / NuNER variants
    pii.jsonl               # 15 PII cases
  results/
    2026-12-14-*.json       # versioned evidence
```

## Run

```bash
uv run python bench/run.py --suite bench/suites/smoke.jsonl --json

uv run python bench/run.py \
  --suite bench/suites/quantization.jsonl \
  --model gliner2.1-multi \
  --variants q4f16,fp16 \
  --repeats 3 \
  --output bench/results/2026-12-14-quant-gliner2.1-multi.json
```

Each case has `id`, `model`, `text`, `schema` and `expected`; `expected` may
contain `entities`, `relations` and `records`. Optional fields are `variant`,
`threshold` and `known_issue`.

The report contains per-case expected/actual payloads, entity/relation/record
F1, record exact-match accuracy, p50/p95 latency and environment metadata.

See [Benchmarks](../docs/BENCH.md) for the current results and interpretation.
