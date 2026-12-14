# Examples

Runnable examples for the library, CLI and REST surfaces. The Python examples
use a deterministic `FakeAdapter` so they run without a model; the CLI examples
use real catalog models and assume the model is already cached.

## Runnable artifacts

| Artifact | What it shows |
|---|---|
| [`examples/quickstart.py`](https://github.matcom.uh.cu/gia-uh/extraction-toolkit/blob/main/examples/quickstart.py) | Core API with `FakeAdapter`, no model download |
| [`examples/cli.sh`](https://github.matcom.uh.cu/gia-uh/extraction-toolkit/blob/main/examples/cli.sh) | End-to-end CLI: variants, verify, entities, relations, batch and records |
| [`examples/schema-entities.yaml`](https://github.matcom.uh.cu/gia-uh/extraction-toolkit/blob/main/examples/schema-entities.yaml) | Entity schema used by the CLI example |
| [`examples/schema-relations.yaml`](https://github.matcom.uh.cu/gia-uh/extraction-toolkit/blob/main/examples/schema-relations.yaml) | Entity + relation schema |
| [`examples/schema-records.yaml`](https://github.matcom.uh.cu/gia-uh/extraction-toolkit/blob/main/examples/schema-records.yaml) | Schema-first record |
| [`examples/batch.jsonl`](https://github.matcom.uh.cu/gia-uh/extraction-toolkit/blob/main/examples/batch.jsonl) | Three rows for `xtk extract-batch` |

```bash
# Install the runtime, download one model, then run the script.
pip install "extraction-toolkit[onnx]"
xtk models download gliner2.1-multi --variant q4f16
./examples/cli.sh
```

## Library

### Entities

```python
from extraction_toolkit import Extractor, schema
from extraction_toolkit.adapters.fake import FakeAdapter

result = Extractor(adapter=FakeAdapter()).extract(
    "Ada works at Acme.",
    schema(entities={"person": "names of people", "company": "companies"}),
)
print([(entity.text, entity.label) for entity in result.entities])
```

With a real cached model:

```python
from extraction_toolkit import Extractor, schema

with Extractor("gliner2.1-multi", variant="q4f16") as extractor:
    result = extractor.extract(
        "Steve Jobs founded Apple Inc. in Cupertino.",
        schema(entities={
            "person": "people",
            "company": "companies",
            "city": "cities",
        }),
    )
    print([(entity.text, entity.label) for entity in result.entities])
```

### Relations

```python
from extraction_toolkit import Extractor, relation, schema
from extraction_toolkit.adapters.fake import FakeAdapter

result = Extractor(adapter=FakeAdapter()).extract(
    "Ada works at Acme.",
    schema(
        entities={"person": "names of people", "organization": "companies"},
        relations={"works_for": relation("person", "organization")},
    ),
)
```

### Records

```python
from extraction_toolkit import Extractor, field, record, records
from extraction_toolkit.adapters.fake import FakeAdapter

result = Extractor(adapter=FakeAdapter()).extract(
    "Ada works at Acme; email ada@acme.com.",
    records({
        "contact": record(
            fields={
                "name": field("string", "full name", required=True),
                "company": field("string", "employer"),
                "email": field("string", "email address"),
            },
            cardinality="many",
            anchor="name",
        )
    }),
)
```

### Batch and async

```python
results = Extractor(adapter=FakeAdapter()).extract_many(
    ["Ada works at Acme.", "Grace works at Nasa."],
    schema(entities={"person": "names of people"}),
)
```

```python
import asyncio

result = asyncio.run(
    Extractor(adapter=FakeAdapter()).aextract(
        "Ada works at Acme.",
        schema(entities={"person": "names of people"}),
    )
)
```

## CLI

The CLI examples below mirror `examples/cli.sh`; the script assumes the models
are already cached and never downloads implicitly.

### Inspect the catalog and variants

```bash
xtk doctor --json
xtk models list
xtk models variants gliner2.1-multi
xtk models variants gliner2.1-multi --json
```

### Download and select a variant

```bash
xtk models download gliner2.1-multi --variant q4f16
xtk models use gliner2.1-multi --variant q4f16
xtk models current
# gliner2.1-multi@q4f16
xtk models verify gliner2.1-multi --variant q4f16
```

The alias form is equivalent:

```bash
xtk models use gliner2.1-multi@q4f16
```

### Entities

```bash
xtk extract \
  --model gliner2.1-multi \
  --variant q4f16 \
  --text "Steve Jobs founded Apple Inc. in Cupertino." \
  --schema examples/schema-entities.yaml \
  --json
```

With inline labels:

```bash
xtk extract \
  --model gliner2.1-multi \
  --text "Steve Jobs founded Apple Inc. in Cupertino." \
  --labels person,company,city \
  --json
```

### Relations

```bash
xtk extract \
  --model gliner-relex-large \
  --text "Alice works at Acme in London." \
  --schema examples/schema-relations.yaml \
  --json
```

### Records

Requires the local `gliner2.5-multi` export to be cached:

```bash
xtk extract \
  --model gliner2.5-multi \
  --variant fp32 \
  --text "Alice works at Acme; email alice@acme.com." \
  --schema examples/schema-records.yaml \
  --json
```

### Batch JSONL

```bash
xtk extract-batch \
  --model gliner2.1-multi \
  --variant q4f16 \
  --input examples/batch.jsonl \
  --schema examples/schema-entities.yaml \
  --json
```

### PII

```bash
xtk extract \
  --model gliner-pii-multi \
  --variant q4f16 \
  --text "Contact john@acme.com or +1 555 0100." \
  --labels email,phone \
  --json
```

### REST server

```bash
xtk serve --model gliner2.1-multi --variant q4f16 --port 8000
```

Then:

```bash
curl -s http://127.0.0.1:8000/v1/extract \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gliner2.1-multi@q4f16",
    "text": "Steve Jobs founded Apple Inc. in Cupertino.",
    "schema": {"entities": {
      "person": "people",
      "company": "companies",
      "city": "cities"
    }}
  }'
```

## REST

The canonical quantization selector is the model alias `id@variant`:

```json
{
  "model": "gliner-pii-multi@q4f16",
  "text": "Contact john@acme.com or +1 555 0100.",
  "schema": {
    "entities": {
      "email": "email addresses",
      "phone": "phone numbers"
    }
  }
}
```

The optional top-level `variant` field remains available as a local extension,
but new clients should use the alias.
