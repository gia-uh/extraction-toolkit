"""Document chunking and offset rebasing.

Chunking is explicit: the caller decides when a document is too long. Offsets in
the returned entities are always rebased onto the original text.
"""

from __future__ import annotations

from dataclasses import dataclass

from .errors import InvalidRequestError
from .results import Entity


@dataclass(frozen=True)
class Chunk:
    """A slice of the original text with absolute offsets."""

    text: str
    start: int
    end: int


def chunk_text(text: str, *, max_chars: int = 4000, overlap: int = 200) -> tuple[Chunk, ...]:
    """Split text into overlapping character windows."""
    if not isinstance(text, str):
        raise InvalidRequestError("text must be a string")
    if max_chars <= 0:
        raise InvalidRequestError("max_chars must be positive")
    if overlap < 0:
        raise InvalidRequestError("overlap must be non-negative")
    overlap = min(overlap, max_chars - 1)
    if len(text) <= max_chars:
        return (Chunk(text=text, start=0, end=len(text)),)

    chunks: list[Chunk] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        chunks.append(Chunk(text=text[start:end], start=start, end=end))
        if end == len(text):
            break
        start = max(start + 1, end - overlap)
    return tuple(chunks)


def rebase_entity(entity: Entity, offset: int) -> Entity:
    """Return ``entity`` with offsets shifted by ``offset``."""
    return Entity(
        text=entity.text,
        label=entity.label,
        start=entity.start + offset,
        end=entity.end + offset,
        score=entity.score,
        score_kind=entity.score_kind,
    )


def dedupe_entities(entities: tuple[Entity, ...]) -> tuple[Entity, ...]:
    """Drop exact duplicate spans, keeping the highest score."""
    best: dict[tuple[int, int, str], Entity] = {}
    for entity in entities:
        key = (entity.start, entity.end, entity.label)
        current = best.get(key)
        if current is None or entity.score > current.score:
            best[key] = entity
    return tuple(sorted(best.values(), key=lambda item: (item.start, item.end, item.label)))


__all__ = ["Chunk", "chunk_text", "dedupe_entities", "rebase_entity"]
