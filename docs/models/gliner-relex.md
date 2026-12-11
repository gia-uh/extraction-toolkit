# GLiNER-relex

- **Contract:** `gliner_relex`
- **Tasks:** entities, relations
- **Records:** not supported
- **Graphs:** `entity_model`, `relation_model`
- **License:** check the upstream checkpoint
- **Status:** catalogued with the self-contained large ONNX export

## Contract notes

`entity_model` returns entity logits, span representations, entity spans,
relation prompt embeddings and an adjacency matrix. The adapter selects candidate
pairs and calls `relation_model` with `span_rep`, `rel_prompts_embedding` and
`candidate_pair_idx`; the output is `relation_logits` and `relation_indices`.

## Limitations

- No records.
- Candidate-pair selection is adapter logic and must be capped.
- Relation quality depends on the entity stage.
