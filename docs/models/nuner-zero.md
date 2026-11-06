# NuNER Zero

- **Contract:** `nuner_zero`
- **Tasks:** entities
- **Records:** not supported
- **Graphs:** `encoder`, token classifier
- **License:** check the upstream checkpoint
- **Status:** planned; export exists, pending F1 verification

## Contract notes

NuNER Zero is a token classifier, not a span grid. The adapter merges contiguous
positive tokens into spans and maps token offsets back to code points. It is a
complement for long entities where span-grid models tend to fragment.

## Limitations

- No relations or records.
- Token merging needs careful handling of subwords and punctuation.
- Threshold calibration is per label.
