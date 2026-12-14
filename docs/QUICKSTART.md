# Quickstart

## Install

```bash
uv sync --all-extras
uv run xtk --version
```

## Exercise the core without a model

The package includes a deterministic adapter for tests and examples:

```python
from extraction_toolkit import Extractor, entities, schema
from extraction_toolkit.adapters.fake import FakeAdapter

extractor = Extractor(adapter=FakeAdapter())
result = extractor.extract(
    "Ada works at Acme.",
    schema(entities={"person": "names of people", "org": "companies"}),
)
for entity in result.entities:
    print(entity.label, entity.text, entity.start, entity.end, entity.score)
```

## Extract records

```python
from extraction_toolkit import Extractor, field, record, records
from extraction_toolkit.adapters.fake import FakeAdapter

schema = records({
    "contact": record(
        fields={
            "name": field("string", "full name", required=True),
            "email": field("string", "email address"),
        },
        anchor="name",
    )
})
result = Extractor(adapter=FakeAdapter()).extract(
    "Ada works at Acme; email ada@acme.com.",
    schema,
)
print(result.records)
```

## Use a real model

Once a model is in the catalog and cache:

```bash
xtk models download gliner2.1-multi --variant q4f16
xtk models use gliner2.1-multi --variant q4f16
xtk extract --model gliner2.1-multi \
  --text "Tim Cook works for Apple." --labels person,org --json

# q4f16 is already the catalog default for this model.
xtk extract --model gliner2.1-multi@q4f16 \
  --text "Tim Cook works for Apple." --labels person,org --json
```

The catalog currently exposes nine models in fifteen variants: GLiNER 2.5, GLiNER 2.1, NuNER Zero / span, BioMed small, PII multi, GLiNER2 base, GLiNER-X large and GLiNER-relex large. GLiNER 2.1, NuNER Zero / span and PII multi default to `q4f16`; PII also has a `q8emb4` edge build.
See [Roadmap](ROADMAP.md) for the remaining families.
