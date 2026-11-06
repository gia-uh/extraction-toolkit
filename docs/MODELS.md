# Models and the cache

## Catalog gate

A model enters `CATALOG` only when:

1. its ONNX graphs exist;
2. the I/O has been inspected (names, shapes, dtypes, tokenizer);
3. a real smoke test produces finite, conforming outputs;
4. its revision and SHA256 are pinned.

Models that are researched but not verified live in [Roadmap](ROADMAP.md), not in
the runtime catalog. `Extractor("...")` never sees a `pending` model.

## Cache layout

```
~/.local/share/extraction-toolkit/
  config.json
  models/
    gliner2.5-multi@fp16/
      model.json
      encoder.onnx
      boundary.onnx
      tokenizer.json
```

`model.json` records the repo, revision, role -> file map, hashes and adapter.
Downloads are atomic: a failed download never appears as a usable cache entry.

## Commands

```bash
xtk models list
xtk models variants gliner2.5-multi
xtk models download gliner2.5-multi --variant fp16
xtk models use gliner2.5-multi --variant fp16
xtk models current
xtk models verify gliner2.5-multi --variant fp16
xtk models delete gliner2.5-multi --variant fp16
```

`xtk models download` is the only command that uses the network.

## Custom models

```bash
xtk models import ./my-model --name my-model --adapter gliner_span \
  --files encoder=encoder.onnx --files tokenizer=tokenizer.json
```

The toolkit never reads the HuggingFace cache.
