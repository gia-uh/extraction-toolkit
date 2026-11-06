# Troubleshooting

## `ModelNotDownloadedError`

The model is in the catalog but not in the cache. Run the hint printed in the
error:

```bash
xtk models download <id> --variant <variant>
```

## `VariantNotFoundError`

Check available variants:

```bash
xtk models variants <id>
```

## `UnsupportedCapabilityError`

The schema asks for a task or decoder the model does not declare. Check
`xtk models list --json` or `extractor.capabilities`. A model with
`record_mode="fields"` cannot be asked for `record_mode="head"`.

## `SchemaRequiredError`

Records require a schema. Build one with `records()` / `record()` / `field()`;
there is no open record extraction.

## `InvalidSchemaError`

Common causes: empty `entities()`, a record without fields, an enum without
`choices`, or an anchor that is not a field.

## `VerificationError`

The downloaded file does not match its pinned hash, or an ONNX session failed to
open. Delete the variant and download it again:

```bash
xtk models delete <id> --variant <variant>
xtk models download <id> --variant <variant>
```

## `ModuleNotFoundError: onnxruntime`

Install the ONNX extra:

```bash
pip install "extraction-toolkit[onnx]"
```

## Server does not start

Install the server extra:

```bash
pip install "extraction-toolkit[server]"
```

## Offsets look wrong

Offsets are code-point offsets, not UTF-8 byte offsets. Check the original text
and use half-open spans (`text[start:end]`).
