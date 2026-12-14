# Benchmarks

The `bench/` directory is a harness, not a test suite.

```bash
uv run python bench/run.py --suite smoke --json
uv run python bench/load.py --model gliner2.5-multi --variant fp16
```

- `bench/suites/*.jsonl`: inputs and expected labels.
- `bench/results/*.json`: timestamped measurements.
- `bench/run.py`: latency, throughput and extraction counts.
- `bench/load.py`: cold load and warmup time.

The harness is present, but no benchmark results are committed yet. Add rows
for the verified models you want to benchmark; the integration suite is the
current source of smoke parity evidence.

## What to measure

- p50/p95 latency per task and per document length;
- entities/relations/records per second;
- offset accuracy on Unicode, URLs, emails and punctuation;
- precision/recall/F1 per label after calibration;
- cold load time and cache size per variant.

Do not publish a quality number without the model revision, variant, dataset and
threshold used to produce it.
