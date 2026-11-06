from __future__ import annotations

import asyncio

from extraction_toolkit import Extractor, field, record, records, relation, schema


def test_entity_extraction(fake_extractor):
    result = fake_extractor.extract(
        "Ada works at Acme.",
        schema(entities={"person": "names", "org": "companies"}),
    )
    assert [entity.label for entity in result.entities] == ["person", "org"]
    assert result.adapter == "fake"
    assert result.request_id


def test_entity_convenience(fake_extractor):
    result = fake_extractor.extract_entities("Ada works at Acme.", ["person"])
    assert result.entities[0].label == "person"


def test_relation_extraction(fake_extractor):
    result = fake_extractor.extract(
        "Ada works at Acme.",
        schema(
            entities={"person": "names", "org": "companies"},
            relations={"works_for": relation("person", "org")},
        ),
    )
    assert result.relations[0].label == "works_for"
    assert result.relations[0].head.label == "person"


def test_record_extraction(fake_extractor):
    result = fake_extractor.extract(
        "Ada works at Acme.",
        records(
            {
                "contact": record(
                    fields={
                        "name": field("string", "full name"),
                        "active": field("bool", "is active"),
                    },
                    anchor="name",
                )
            }
        ),
    )
    assert result.record_mode == "fields"
    assert result.records[0].fields["active"] is True


def test_lifecycle_and_model_info(fake_extractor):
    assert fake_extractor.is_loaded is False
    fake_extractor.warmup()
    assert fake_extractor.is_loaded is True
    assert fake_extractor.model_info().status == "custom"
    with fake_extractor as entered:
        assert entered is fake_extractor
    assert fake_extractor.is_loaded is False


def test_batch_and_async(fake_extractor):
    results = fake_extractor.extract_many(
        ["Ada works at Acme.", "Grace works at Nasa."],
        schema(entities={"person": "names"}),
    )
    assert len(results) == 2

    async def run():
        return await fake_extractor.aextract(
            "Ada works at Acme.", schema(entities={"person": "names"})
        )

    assert asyncio.run(run()).entities[0].label == "person"


def test_injected_adapter_can_be_reused_after_close(fake_adapter):
    extractor = Extractor(adapter=fake_adapter)
    extractor.warmup()
    extractor.close()
    assert extractor.extract_entities("Ada", ["person"]).entities
