# Benchmarks

The `bench/` directory is a reproducible latency and parity harness. It is not a
general-quality benchmark and it never downloads models: the selected variants
must already be in the toolkit cache.

## Suites

| Suite | Cases | What it checks |
|---|---:|---|
| [`bench/suites/smoke.jsonl`](https://github.matcom.uh.cu/gia-uh/extraction-toolkit/blob/main/bench/suites/smoke.jsonl) | 9 | One entity/relation/record case per catalog model |
| [`bench/suites/records.jsonl`](https://github.matcom.uh.cu/gia-uh/extraction-toolkit/blob/main/bench/suites/records.jsonl) | 3 | Schema-first records: one, missing field, multi-record |
| [`bench/suites/quantization.jsonl`](https://github.matcom.uh.cu/gia-uh/extraction-toolkit/blob/main/bench/suites/quantization.jsonl) | 7 | GLiNER 2.1 and NuNER Zero/span across variants |
| [`bench/suites/pii.jsonl`](https://github.matcom.uh.cu/gia-uh/extraction-toolkit/blob/main/bench/suites/pii.jsonl) | 15 | PII email/phone/address/ID cases across variants |

Every case contains `id`, `model`, `text`, `schema`, `expected` and optionally
`variant`, `threshold` and `known_issue`. The expected block can contain
entities, relations and records:

```json
{
  "id": "pii-1",
  "model": "gliner-pii-multi",
  "text": "Contact john@acme.com or +1 555 0100.",
  "schema": {"entities": {"email": "email addresses", "phone": "phone numbers"}},
  "expected": {"entities": [
    {"text": "john@acme.com", "label": "email"},
    {"text": "+1 555 0100", "label": "phone"}
  ]}
}
```

## Run

```bash
# One fixed suite, default variants.
uv run python bench/run.py --suite bench/suites/smoke.jsonl --json

# Compare variants for one model.
uv run python bench/run.py \
  --suite bench/suites/quantization.jsonl \
  --model gliner2.1-multi \
  --variants q4f16,fp16 \
  --json

# Save a versioned result.
uv run python bench/run.py \
  --suite bench/suites/pii.jsonl \
  --model gliner-pii-multi \
  --variants q4f16,fp16,q8emb4,int8 \
  --repeats 2 \
  --output bench/results/2026-12-14-quant-pii.json
```

The harness warms the model before measuring, computes post-warmup p50/p95
latency, exact-match counts, entity F1, relation F1, record field F1 and record
exact-match accuracy. `known_issue` cases are counted separately.

## Results (2026-12-14)

Environment: Python 3.12.7, ONNX Runtime 1.22.1, NumPy 2.2.6, tokenizers 0.22.1,
Linux x86_64, CPU.

Smoke suite (9/9 cases matched):

| Model alias | p50 ms |
|---|---:|
| `gliner2.5-multi@fp32` | 150 |
| `gliner2.1-multi@q4f16` | 90 |
| `nuner-zero@q4f16` | 258 |
| `nuner-zero-span@q4f16` | 278 |
| `gliner-biomed-small@fp32` | 12 |
| `gliner-pii-multi@q4f16` | 88 |
| `gliner2-base@fp32` | 33 |
| `gliner-x-large@fp32` | 58 |
| `gliner-relex-large@fp32` | 114 |

Records suite (`gliner2.5-multi@fp32`, p50 33 ms):

- 2/3 records exact.
- The multi-record case is a **known issue** (`record-many-email-association`):
  field values are assigned to the wrong instance when two records share the
  same schema. Field-level F1 is 1.0 because all values exist, but exact record
  association is 0/1. This is documented in the model card.
- Result: `bench/results/2026-12-14-records.json`.

Quantization suites:

| Model | Variant | F1 | Exact cases | p50 ms |
|---|---|---:|---:|---:|
| `gliner2.1-multi` | `q4f16` | 0.857 | 1/3 | 89 |
| `gliner2.1-multi` | `fp16` | 0.842 | 0/3 | 101 |
| `nuner-zero` | `q4f16` | 1.000 | 2/2 | 244 |
| `nuner-zero` | `fp16` | 1.000 | 2/2 | 299 |
| `nuner-zero-span` | `q4f16` | 1.000 | 2/2 | 253 |
| `nuner-zero-span` | `fp16` | 1.000 | 2/2 | 300 |
| `gliner-pii-multi` | `q4f16` | 0.926 | 13/15 | 86 |
| `gliner-pii-multi` | `fp16` | 0.926 | 13/15 | 98 |
| `gliner-pii-multi` | `q8emb4` | 0.926 | 13/15 | 21 |
| `gliner-pii-multi` | `int8` | 0.486 | 2/15 | 14 |

`int8` is **not catalogued**: it is fast but loses too much recall. `q8emb4` is
the measured edge build; `q4f16` remains the default for PII.

Result files:

- `bench/results/2026-12-14-smoke.json`
- `bench/results/2026-12-14-records.json`
- `bench/results/2026-12-14-quant-gliner2.1-multi.json`
- `bench/results/2026-12-14-quant-nuner-zero.json`
- `bench/results/2026-12-14-quant-nuner-zero-span.json`
- `bench/results/2026-12-14-quant-pii.json`

Each file includes the suite path, environment, model/variant alias, aggregate
counts, per-case expected/actual payloads and latency samples.

## Interpreting the numbers

- These are fixed regression suites, not a general-quality benchmark.
- Do not compare scores across different schemas or thresholds.
- Latency is post-warmup but machine-dependent; compare results generated on
  the same environment.
- A small F1 difference is not automatically a reason to change a default;
  exact-case regressions and field-association errors matter.
- The model cards keep the longer provenance and limitations; this page only
  records the reproducible evidence.

## Adding a case

1. Add one JSONL line with a stable `id`.
2. Put the exact schema under `schema` and the gold under `expected`.
3. Use `variant` only when the case is specific to one build.
4. Mark known defects with `known_issue`; do not hide a failing case.
5. Run the suite with `--repeats` and save the result under `bench/results/`.

Do not publish a quality number without the model revision, variant, dataset,
threshold and environment that produced it.
