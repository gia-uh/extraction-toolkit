# Supervised token models

- **Contract:** `supervised_token`
- **Tasks:** entities
- **Records:** not supported
- **Status:** v1.1

Fixed-label token classifiers (Medical-NER, Wikineural, JobBERT, PII families)
share one contract: a token-level classifier over a fixed label set. They are
useful when the domain and labels are known and zero-shot quality is not enough.

## Contract notes

The catalog entry declares `zero_shot=False` and `labels=(...)`. The caller may
only request labels in that tuple; anything else is
`UnsupportedCapabilityError`.

## Limitations

- Not zero-shot.
- One model per label set/domain.
- Offsets require the same word-index/Unicode tests as the zero-shot adapters.
