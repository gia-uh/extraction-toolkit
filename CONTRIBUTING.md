# Contributing

## Development environment

```bash
uv sync --all-extras
uv run ruff check src tests bench
uv run pytest -q
```

The fast suite must run without downloading a model or importing `onnxruntime`.
Real-model tests are marked `integration` and are opt-in with `-m integration`.

## Rules

- The runtime is ONNX-only. PyTorch belongs to an optional export toolchain, never
  to `src/extraction_toolkit`.
- The catalog contains only models whose ONNX I/O has been verified.
- Every adapter is written against a real export. No speculative adapters.
- Keep the library the superset: wire concepts live in `contracts/`, not in the
  core.
- New public behaviour needs a test and a docs update.
