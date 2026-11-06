# Glossary

| Term | Meaning |
|---|---|
| **adapter** | Class that knows a model contract: prompt, tensors, decoding. |
| **capability** | What a model/export can do: tasks, relations, records, decoder, limits. |
| **catalog** | Curated tuple of verified, runnable models. |
| **contract** | Semantic model family a adapter implements (e.g. `gliner_span`). |
| **decoder** | How records are produced: `fields` or `head`. |
| **entity** | A span with label, offsets and score. |
| **evidence** | Entity spans that support a record field. |
| **fields** | Record decoder where schema fields become queries and the adapter assembles records. |
| **graph** | One ONNX file with a role (`encoder`, `boundary`, `span_rep`, ...). |
| **head** | Record decoder where the graph contains a record head. |
| **record** | Instance of the caller schema: `type`, `fields`, `evidence`. |
| **relation** | Directed pair of entities with a label and score. |
| **schema** | Caller description of entities, relations or records. |
| **variant** | Downloadable build of a model: graphs, files, hashes, quant. |
