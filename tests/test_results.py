from __future__ import annotations

import pytest

from extraction_toolkit import Entity, Extraction, Record, Relation, Usage


def test_usage_total_and_validation():
    usage = Usage(input_tokens=3, output_tokens=0)
    assert usage.total_tokens == 3
    assert usage.to_dict()["total_tokens"] == 3
    with pytest.raises(ValueError):
        Usage(input_tokens=-1)


def test_entity_offsets_and_payload():
    entity = Entity(text="Ada", label="person", start=0, end=3, score=0.9)
    assert entity.length == 3
    assert entity.to_dict()["text"] == "Ada"
    with pytest.raises(ValueError):
        Entity(text="Ada", label="person", start=3, end=1, score=0.9)


def test_relation_and_record_payload():
    head = Entity(text="Ada", label="person", start=0, end=3, score=0.9)
    tail = Entity(text="Acme", label="org", start=14, end=18, score=0.8)
    relation = Relation(head=head, tail=tail, label="works_for", score=0.8)
    record = Record(type="contact", fields={"name": "Ada"}, evidence={"name": (head,)})
    extraction = Extraction(
        entities=(head,),
        relations=(relation,),
        records=(record,),
        model="fake",
        usage=Usage(input_tokens=5),
    )
    payload = extraction.to_payload()
    assert payload["entities"][0]["text"] == "Ada"
    assert payload["relations"][0]["label"] == "works_for"
    assert payload["records"][0]["evidence"]["name"][0]["start"] == 0
    assert payload["usage"]["total_tokens"] == 5
