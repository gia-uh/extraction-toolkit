from __future__ import annotations

import pytest

from extraction_toolkit import (
    Capabilities,
    Entity,
    ExtractionOptions,
    Extractor,
    Relation,
    SchemaExtractor,
    TaskResult,
    TruncationError,
    UnsupportedCapabilityError,
    relation,
    schema,
)
from extraction_toolkit.adapters import (
    EntityExtractor,
    RelationExtractor,
    validate_adapter_contract,
)


class EntityOnlyAdapter:
    name = "entity-only"
    capabilities = Capabilities(tasks=frozenset({"entities"}))

    def extract_entities(self, engine, text, labels, *, options):
        return TaskResult(
            entities=tuple(
                Entity(text=label, label=label, start=0, end=len(label), score=0.9)
                for label in labels
            )
        )


class RelationTextAdapter:
    name = "relation-text"
    capabilities = Capabilities(
        tasks=frozenset({"relations"}),
        relation_input="text",
    )

    def extract_relations(self, engine, text, relations, entities, *, options):
        head = Entity(text="Ada", label="person", start=0, end=3, score=0.9)
        tail = Entity(text="Acme", label="org", start=14, end=18, score=0.9)
        return TaskResult(
            relations=tuple(Relation(head=head, tail=tail, label=label, score=0.8) for label in relations)
        )


class JointAdapter:
    name = "joint"
    capabilities = Capabilities(
        tasks=frozenset({"entities", "relations"}),
        architectures=frozenset({"joint"}),
        record_modes=frozenset(),
    )

    def __init__(self) -> None:
        self.calls = 0

    def extract(self, engine, text, schema, *, options):
        self.calls += 1
        head = Entity(text="Ada", label="person", start=0, end=3, score=0.9)
        tail = Entity(text="Acme", label="org", start=14, end=18, score=0.9)
        return TaskResult(
            entities=(head, tail),
            relations=(Relation(head=head, tail=tail, label="works_for", score=0.8),),
        )


class TruncatingAdapter:
    name = "truncating"
    capabilities = Capabilities(tasks=frozenset({"entities"}))

    def extract(self, engine, text, schema, *, options):
        return TaskResult(
            entities=(Entity(text="Ada", label="person", start=0, end=3, score=0.9),),
            warnings=("input was truncated",),
            truncated=True,
        )


def _entity_schema():
    return schema(entities={"person": "names"})


def _relation_schema():
    return schema(
        entities={"person": "names", "org": "companies"},
        relations={"works_for": relation("person", "org")},
    )


def test_entity_only_adapter_does_not_implement_relations():
    adapter = EntityOnlyAdapter()
    assert isinstance(adapter, EntityExtractor)
    assert not isinstance(adapter, RelationExtractor)
    assert not isinstance(adapter, SchemaExtractor)
    validate_adapter_contract(adapter)

    extractor = Extractor(adapter=adapter)
    with pytest.raises(UnsupportedCapabilityError):
        extractor.extract("Ada works at Acme.", _relation_schema())


def test_relation_only_adapter_can_be_composed_without_entity_protocol():
    adapter = RelationTextAdapter()
    validate_adapter_contract(adapter)
    result = Extractor(adapter=adapter).extract(
        "Ada works at Acme.",
        schema(relations={"works_for": relation("person", "org")}),
    )
    assert result.relations[0].label == "works_for"


def test_relation_mentions_requires_entities():
    adapter = RelationTextAdapter()
    adapter.capabilities = Capabilities(
        tasks=frozenset({"relations"}),
        relation_input="mentions",
    )
    with pytest.raises(UnsupportedCapabilityError):
        Extractor(adapter=adapter).extract(
            "Ada works at Acme.",
            schema(relations={"works_for": relation("person", "org")}),
        )


def test_joint_adapter_is_called_once():
    adapter = JointAdapter()
    assert isinstance(adapter, SchemaExtractor)
    result = Extractor(adapter=adapter).extract(
        "Ada works at Acme.",
        schema(
            entities={"person": "names", "org": "companies"},
            relations={"works_for": relation("person", "org")},
        ),
    )
    assert adapter.calls == 1
    assert len(result.entities) == 2
    assert result.relations[0].label == "works_for"


def test_strict_uses_adapter_warnings_and_truncation():
    adapter = TruncatingAdapter()
    result = Extractor(adapter=adapter).extract("Ada", _entity_schema())
    assert result.truncated is True
    assert "input was truncated" in result.warnings

    with pytest.raises(TruncationError):
        Extractor(adapter=adapter, strict=True).extract("Ada", _entity_schema())


def test_adapter_options_are_per_task():
    options = ExtractionOptions(entity_threshold=0.2, relation_threshold=0.8)
    assert options.for_task("entities") == 0.2
    assert options.for_task("relations") == 0.8
