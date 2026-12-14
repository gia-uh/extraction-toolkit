# FAQ

## Does the toolkit classify?

No. It receives an already-resolved schema. Classification belongs to
`decision-toolkit` or the app that calls the extractor.

## Does every record extraction need a schema?

Yes. `fields` and `head` both use the caller schema. “Head” means the graph
contains a record head, not that the schema disappears.

## Which license applies to models?

The toolkit is an aggregator and its code is MIT. Model weights are not bundled
and keep their upstream licenses. The selected model dictates commercial use:
**GLiNER-X large is CC BY-NC-SA 4.0 (non-commercial)** and remains available for
non-commercial work; Apache-2.0/MIT models do not carry that restriction. Some ONNX conversions have no explicit
license card, so the upstream checkpoint license applies. See
[Licensing and provenance](LICENSES.md).

## Can I use a local ONNX model?

Yes:

```python
Extractor.from_onnx("./model", adapter="gliner_span", files={...})
```

Custom models bypass catalog verification; you own the contract and license.

## Does it use PyTorch?

No. The runtime is ONNX Runtime. PyTorch belongs to an optional export toolchain
outside this package.

## Does it read the HuggingFace cache?

No. Downloads go to the toolkit cache (`~/.local/share/extraction-toolkit/models`)
and are hash-checked. `xtk models download` is the only network command.

## Can I run it on GPU?

The current engine opens `CPUExecutionProvider` only. GPU providers are a future
extension, not a v0.1 promise.

## Why only verified models?

Only exports with a real adapter, inspected I/O, pinned revision and hashes enter
the catalog. The current catalog has nine models and fifteen variants; planned
or incompatible builds stay in [Roadmap](ROADMAP.md) or in the local cache.

## What is `record_mode`?

The decoder declared by the export: `fields` (adapter assembles records from
field spans) or `head` (the graph has a record head). It is a capability, not a
wire preference.

## How do I add a model?

1. Verify the ONNX I/O and run a smoke test.
2. Add a `Variant` with repo, graphs, hashes and revision.
3. Implement or reuse the contract adapter.
4. Add a model card and tests.
5. Only then add it to `CATALOG`.
