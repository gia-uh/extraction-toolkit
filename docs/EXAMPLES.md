# Examples

The examples below use the deterministic `FakeAdapter` so they run without a
model. They show the public shape of the API, not model quality.

## Entities

```python
from extraction_toolkit import Extractor, entities, schema
from extraction_toolkit.adapters.fake import FakeAdapter

result = Extractor(adapter=FakeAdapter()).extract(
    "Ada works at Acme.",
    schema(entities={"person": "names of people", "org": "companies"}),
)
```

## Relations

```python
from extraction_toolkit import Extractor, relation, relations, schema
from extraction_toolkit.adapters.fake import FakeAdapter

result = Extractor(adapter=FakeAdapter()).extract(
    "Ada works at Acme.",
    schema(
        entities={"person": "names of people", "org": "companies"},
        relations={"works_for": relation("person", "org")},
    ),
)
```

## Records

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

## Batch

```python
results = Extractor(adapter=FakeAdapter()).extract_many(
    ["Ada works at Acme.", "Grace works at Nasa."],
    schema(entities={"person": "names of people"}),
)
```

## Async

```python
import asyncio

result = asyncio.run(
    Extractor(adapter=FakeAdapter()).aextract(
        "Ada works at Acme.",
        schema(entities={"person": "names of people"}),
    )
)
```
