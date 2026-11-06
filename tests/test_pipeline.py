from __future__ import annotations

from extraction_toolkit import Entity
from extraction_toolkit.pipeline import chunk_text, dedupe_entities, rebase_entity


def test_short_text_is_one_chunk():
    chunks = chunk_text("hello", max_chars=10)
    assert len(chunks) == 1
    assert chunks[0].start == 0
    assert chunks[0].end == 5


def test_chunks_overlap_and_cover_text():
    text = "x" * 100
    chunks = chunk_text(text, max_chars=30, overlap=5)
    assert chunks[0].start == 0
    assert chunks[-1].end == 100
    assert chunks[1].start == 25


def test_rebase_and_dedupe():
    first = Entity(text="Ada", label="person", start=0, end=3, score=0.5)
    second = Entity(text="Ada", label="person", start=5, end=8, score=0.9)
    rebased = rebase_entity(first, 10)
    assert rebased.start == 10
    deduped = dedupe_entities((first, Entity("Ada", "person", 0, 3, 0.9), second))
    assert len(deduped) == 2
    assert deduped[0].score == 0.9
