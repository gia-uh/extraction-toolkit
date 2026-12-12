# Installation

Requires Python 3.12 or newer.

## From PyPI

```bash
pip install "extraction-toolkit[onnx]"
xtk --version
```

The core package only needs `huggingface_hub` and `PyYAML`; add `[onnx]` to run
models, `[server]` for the REST API and `[tracing]` for OpenTelemetry.

## From source

```bash
git clone https://github.matcom.uh.cu/gia-uh/extraction-toolkit.git
cd extraction-toolkit
uv sync --all-extras
uv run xtk --version
```

## Extras

| Extra | Adds |
|---|---|
| `[onnx]` | `onnxruntime`, `tokenizers`, `numpy` |
| `[server]` | FastAPI, Uvicorn, python-multipart |
| `[tracing]` | OpenTelemetry API |

The core package has only `huggingface_hub` and `PyYAML` as mandatory
dependencies. Importing `extraction_toolkit` does not import ONNX Runtime.

```bash
pip install "extraction-toolkit[onnx]"
pip install "extraction-toolkit[onnx,server,tracing]"
```

## Toolkit home

Models and configuration live in `~/.local/share/extraction-toolkit/` by
default. There are no environment variables; pass `--home` or `home=` for tests
and alternative installations.

```bash
xtk --home /tmp/xtk-home models list
```
