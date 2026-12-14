# Licensing and provenance

`extraction-toolkit` is an **aggregator**. The toolkit code is MIT licensed;
model **weights are not bundled** in the wheel or sdist. They are downloaded from
the pinned repositories listed in the catalog and keep their own licenses. The
selected model, not the toolkit package, determines whether a deployment is
commercial.

The table below records the license of the upstream checkpoint and any caveat
about the ONNX conversion. A conversion repository without an explicit license
card does not override the upstream checkpoint license; it also does not grant
extra rights. Check the upstream card before redistribution or commercial use.

| Model | Upstream weights | ONNX export / conversion | Notes |
|---|---|---|---|
| GLiNER 2.5 multi | Apache-2.0 (`fastino/gliner2.5-multi-v1`) | local `mininvox` export | Local-only; not downloadable from the catalog. Prepare it locally. |
| GLiNER 2.1 multi | Apache-2.0 (`urchade/gliner_multi-v2.1`) | `onnx-community/gliner_multi-v2.1` | The ONNX repo has no explicit license card; the upstream checkpoint is Apache-2.0. |
| NuNER Zero | MIT (`numind/NuNER_Zero`) | `onnx-community/NuNER_Zero` | The ONNX repo has no explicit license card; the upstream checkpoint is MIT. |
| NuNER Zero span | MIT (`numind/NuNER_Zero-span`) | `onnx-community/NuNER_Zero-span` | Same caveat as NuNER Zero. |
| GLiNER-BioMed small | Apache-2.0 (`Ihor/gliner-biomed-small-v1.0`) | `rahulrajsonu/medisync-gliner-biomed-small-onnx` | The ONNX export declares Apache-2.0. |
| GLiNER PII multi | Apache-2.0 (`urchade/gliner_multi_pii-v1`) | `onnx-community/gliner_multi_pii-v1` | The ONNX repo has no explicit license card. The `q8emb4` conversion (`greg-gajda`) declares Apache-2.0; it is a community edge build, not an official export. |
| GLiNER2 base | Apache-2.0 (`fastino/gliner2-base-v1`) | `lion-ai/gliner2-base-v1-onnx` | The ONNX export declares Apache-2.0. |
| GLiNER-X large | **CC BY-NC-SA 4.0** (`knowledgator/gliner-x-large-v0.5`) | `piotrekwitek/gliner-x-large-v0.5-onnx` | **Non-commercial use is supported.** Commercial use requires permission from the upstream rights holder. The ONNX repo has no license card; the tokenizer/config come from the upstream checkpoint. The weights are not bundled. |
| GLiNER-relex large | Apache-2.0 (`knowledgator/gliner-relex-large-v1.0`) | `Yoctottainc/gliner-relex-large-v1.0-onnx` | The ONNX export declares Apache-2.0. |
| GLiFormer | unknown / check upstream | not catalogued | Excluded because the current ONNX heads are not self-contained. |

## Local `q4` builds

`tools/quantize_onnx.py` creates a **local** `q4` build from a cached variant.
These builds are not catalogued, have no public pinned download and inherit the
license of their source checkpoint. They are the user's responsibility.

## Practical rules

- Do not assume that an ONNX conversion is Apache-2.0 just because another entry
  in the catalog is.
- GLiNER-X large stays in the catalog because non-commercial use is a valid
  deployment. Do not use it commercially without checking the CC BY-NC-SA 4.0
  terms and obtaining permission from the upstream rights holder.
- The PII model is intended for redaction workflows; validate it on your locale
  and dataset before relying on it.
- Model downloads are explicit: `xtk models download` is the only network
  command. The package itself contains no model weights.
- If you redistribute a model file, include the upstream license and attribution
  for that model.

The catalog pins revisions and SHA256 for reproducibility; that is not a
license grant.
