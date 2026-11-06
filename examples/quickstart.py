"""Run the core without downloading a model.

    uv run python examples/quickstart.py
"""

from __future__ import annotations

from extraction_toolkit import Extractor, field, record, records, schema
from extraction_toolkit.adapters.fake import FakeAdapter


def main() -> None:
    extractor = Extractor(adapter=FakeAdapter())
    entity_result = extractor.extract(
        "Ada works at Acme.",
        schema(entities={"person": "names of people", "org": "companies"}),
    )
    print("entities:", entity_result.to_payload())

    record_result = extractor.extract(
        "Ada works at Acme; email ada@acme.com.",
        records(
            {
                "contact": record(
                    fields={
                        "name": field("string", "full name", required=True),
                        "company": field("string", "employer"),
                        "email": field("string", "email address"),
                    },
                    anchor="name",
                )
            }
        ),
    )
    print("records:", record_result.to_payload())


if __name__ == "__main__":
    main()
