# Benchmarks

```bash
uv run python bench/run.py --suite smoke --json
uv run python bench/load.py --model gliner2.5-multi --variant fp16
```

`run.py` reads a JSONL suite and reports latency and extraction counts. `load.py`
measures cold load and warmup. Results are written to `bench/results/` when
`--output` is passed.

The smoke suite is empty in the scaffold; add rows when the first verified model
lands.
