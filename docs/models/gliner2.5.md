# GLiNER 2.5

- **Contract:** `gliner25_boundary`
- **Tasks:** entities, relations, records
- **Decoder:** `fields`
- **Graphs:** `encoder`, `boundary`, optional `relation_scorer`
- **License:** Apache-2.0
- **Status:** catalogued

## Contract notes

The schema is rendered as `( [P] entities ( [E] label ... ) ) [SEP_TEXT] text`.
The boundary graph returns candidate spans, `null` logits and pair logits.
Decoding uses sigmoid, a per-label threshold and overlap suppression.

Relations use a second graph (`relation_scorer`) over word states and candidate
pairs. Records use the `fields` decoder: every field is a query, and the adapter
groups spans by anchor/cardinality.

## Variants

- `fp32` — default, local `mininvox` export, 1155.7 MB.
- `int8` — edge, local `mininvox` export, 364.0 MB; smoke parity for entities
  and relations, not a quality reference.

## Limitations

- Multi-record grouping is adapter logic, not a model head.
- Field coherence is not modeled by the boundary.
- Types and normalization are applied after the span.
