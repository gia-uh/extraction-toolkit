# Variants and quantization

A **variant** is one downloadable build of a model. It owns its graphs, files,
hashes, revision, size and measured latency.

```python
Variant(
    name="fp16",
    repo="org/model-onnx",
    graphs=(
        GraphSpec(role="encoder", file="encoder.onnx", sha256="..."),
        GraphSpec(role="boundary", file="boundary.onnx", sha256="..."),
        GraphSpec(role="tokenizer", file="tokenizer.json", sha256="..."),
    ),
    quant="fp16",
    size_mb=577.1,
    role="default",
    revision="...",
)
```

## Roles

| Role | Meaning |
|---|---|
| `default` | normal choice |
| `quality` | larger/slower build with the best quality |
| `edge` | smallest build for constrained hardware |

The first `default` variant is selected when the caller does not pass a variant.

## Aliases

REST and CLI accept the standard `id@variant` form:

```
gliner2.5-multi@fp16
```

There is no separate non-standard `variant` field in the wire contract; the
optional `variant` field is a local convenience.

## Hashes

Every graph and external-data file can pin a SHA256. `xtk models verify` checks
the files and opens each ONNX session. A missing or mismatched hash fails with
`VerificationError`.
