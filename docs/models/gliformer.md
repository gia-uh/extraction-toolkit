# GLiFormer

- **Contract:** `gliformer`
- **Tasks:** entities, relations, records
- **Decoder:** `head`
- **Graphs:** `encoder`, `ner`, `relations`, `structuring` (base export also
  includes `rnn` and `classification`)
- **License:** check the upstream checkpoint
- **Status:** excluded until a self-contained ONNX export exists

## Contract notes

- `encoder`: `input_ids`, `attention_mask` → token embeddings.
- `ner`: words, mask, child classes, parent → NER logits.
- `relations`: words, spans, relation prompts → relation logits.
- `structuring`: words, spans, parent → `membership`, `objectness`,
  `anchor_mask`.

The `structuring` head decodes up to 100 record instances. The schema is encoded
in candidate spans and the parent prompt; the head is zero-shot over the caller
schema.

## Limitations

- The head's 100-instance ceiling is a hard limit.
- Large-checkpoint behavior must be confirmed; the verified I/O is the base
  export.
