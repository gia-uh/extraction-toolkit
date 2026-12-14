"""GLiNER 2.5 boundary adapter.

Prompt contract (ported from the verified mininvox export)::

    ( [P] entities ( [E] label … ) ) [SEP_TEXT] words…
    ( [P] relation ( [R] head [R] tail ) )
    ( [P] record ( [E] field … ) )

encoder -> hidden states
boundary -> pair_logits, candidate_indices, candidate_valid, null_logits
relation_scorer -> relation logits over candidate word pairs
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..catalog import Capabilities
from ..engine import OnnxEngine, encode
from ..errors import AdapterError, UnsupportedCapabilityError
from ..options import ExtractionOptions
from ..results import Entity, Record, Relation, TaskResult, Usage
from ..schema import (
    ExtractionSchema,
    FieldSpec,
    RecordSpec,
)

WORD_PATTERN = re.compile(
    r"(?:https?://[^\s]+|www\.[^\s]+)"
    r"|[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}"
    r"|@[a-z0-9_]+"
    r"|[\w]+(?:[-_][\w]+)*"
    r"|\S",
    re.IGNORECASE | re.UNICODE,
)


@dataclass(frozen=True)
class _Word:
    text: str
    start: int
    end: int


@dataclass(frozen=True)
class _Span:
    start_word: int
    end_word: int
    score: float


@dataclass(frozen=True)
class _RelationGroup:
    name: str
    head_label: str
    tail_label: str
    head_query: int
    tail_query: int


class Gliner25BoundaryAdapter:
    """Schema-driven GLiNER 2.5 adapter."""

    name = "gliner25_boundary"
    required_roles = frozenset({"encoder", "boundary", "tokenizer"})
    capabilities = Capabilities(
        tasks=frozenset({"entities", "relations", "records"}),
        architectures=frozenset({"boundary"}),
        decoders={
            "entities": frozenset({"boundary"}),
            "relations": frozenset({"relation_scorer"}),
            "records": frozenset({"fields"}),
        },
        relation_input="joint",
        record_modes=frozenset({"fields"}),
        modalities=frozenset({"text"}),
        languages=("multi", "en"),
        max_context=512,
    )

    def __init__(self, **options: Any) -> None:
        self.options = dict(options)

    def extract(
        self,
        engine: OnnxEngine | None,
        text: str,
        schema: ExtractionSchema,
        *,
        options: ExtractionOptions,
    ) -> TaskResult:
        if engine is None:
            raise AdapterError("GLiNER 2.5 needs an OnnxEngine")
        if schema.attributes is not None:
            raise UnsupportedCapabilityError(
                "this GLiNER 2.5 export does not implement span attributes"
            )

        source = text
        normalized = _normalize(source)
        words = _split_words(normalized)
        if not words:
            return TaskResult()

        schema_tokens, entity_queries, relation_groups, record_groups, query_count = _build_prompt(
            schema
        )
        if query_count == 0:
            return TaskResult()
        packed = _pack(engine.tokenizer, schema_tokens, words)
        hidden = engine.session("encoder").run(
            None,
            {
                "input_ids": np.asarray([packed.input_ids], dtype=np.int64),
                "attention_mask": np.ones((1, len(packed.input_ids)), dtype=np.int64),
            },
        )[0]

        word_states = hidden[0][packed.word_first][None, :, :].astype(np.float32)
        query_states = hidden[0][packed.query_positions][None, :, :].astype(np.float32)
        boundary = engine.session("boundary")
        boundary_outputs = _run_by_name(
            boundary,
            {
                "token_states": word_states,
                "text_mask": np.ones((1, len(words)), dtype=bool),
                "query_states": query_states,
                "query_mask": np.ones((1, query_count), dtype=bool),
            },
        )
        pair = np.asarray(boundary_outputs["pair_logits"])
        candidate_indices = np.asarray(boundary_outputs["candidate_indices"])
        candidate_valid = np.asarray(boundary_outputs["candidate_valid"])

        def decode(query: int, threshold: float, cap: int = 1000) -> list[_Span]:
            return _decode_spans(
                pair,
                candidate_indices,
                candidate_valid,
                query,
                len(words),
                threshold,
                cap,
            )

        entities: list[Entity] = []
        for label, query in entity_queries:
            threshold = options.label_thresholds.get(label, options.entity_threshold)
            for span in decode(query, threshold):
                entity = _entity_from_span(source, words, span, label)
                if entity is not None:
                    entities.append(entity)

        relations: list[Relation] = []
        if relation_groups:
            relations = self._relations(
                engine,
                source,
                words,
                hidden,
                packed.word_first,
                packed.query_positions,
                relation_groups,
                decode,
                options,
            )

        records: list[Record] = []
        for record_type, spec, field_queries in record_groups:
            records.extend(
                _assemble_record(
                    source,
                    words,
                    record_type,
                    spec,
                    field_queries,
                    decode,
                    options,
                )
            )

        return TaskResult(
            entities=tuple(entities),
            relations=tuple(relations),
            records=tuple(records),
            usage=Usage(input_tokens=len(packed.input_ids), estimated=True),
        )

    def _relations(
        self,
        engine: OnnxEngine,
        source: str,
        words: list[_Word],
        hidden: Any,
        word_first: list[int],
        query_positions: list[int],
        groups: list[_RelationGroup],
        decode: Any,
        options: ExtractionOptions,
    ) -> list[Relation]:
        try:
            relation_session = engine.session("relation_scorer")
        except Exception as error:  # noqa: BLE001 - report a typed adapter failure
            raise AdapterError(
                "the export declares relations but has no 'relation_scorer' graph"
            ) from error

        word_states = hidden[0][word_first][None, :, :].astype(np.float32)
        query_states = np.zeros((1, len(groups), 1536), dtype=np.float32)
        for index, group in enumerate(groups):
            query_states[0, index, :768] = hidden[0][query_positions[group.head_query]]
            query_states[0, index, 768:] = hidden[0][query_positions[group.tail_query]]

        candidates: list[tuple[int, int, int, int, int, float]] = []
        for group_index, group in enumerate(groups):
            heads = decode(group.head_query, options.argument_threshold, 32)
            tails = decode(group.tail_query, options.argument_threshold, 32)
            local: list[tuple[int, int, int, int, int, float]] = []
            for head in heads:
                for tail in tails:
                    if (head.start_word, head.end_word) == (tail.start_word, tail.end_word):
                        continue
                    local.append(
                        (
                            group_index,
                            head.start_word,
                            head.end_word,
                            tail.start_word,
                            tail.end_word,
                            head.score + tail.score,
                        )
                    )
            local.sort(key=lambda item: item[5], reverse=True)
            candidates.extend(local[:64])
        if not candidates:
            return []

        hs = np.asarray([item[1] for item in candidates], dtype=np.int64)
        he = np.asarray([item[2] for item in candidates], dtype=np.int64)
        ts = np.asarray([item[3] for item in candidates], dtype=np.int64)
        te = np.asarray([item[4] for item in candidates], dtype=np.int64)
        ridx = np.asarray([item[0] for item in candidates], dtype=np.int64)
        logits = np.asarray(
            relation_session.run(
                None,
                {
                    "word_states": word_states,
                    "query_states": query_states,
                    "hs": hs,
                    "he": he,
                    "ts": ts,
                    "te": te,
                    "ridx": ridx,
                },
            )[0]
        ).reshape(-1)

        relations: list[Relation] = []
        for candidate, logit in zip(candidates, logits, strict=False):
            score = _sigmoid(float(logit))
            if score < options.relation_threshold:
                continue
            group = groups[candidate[0]]
            head = _entity_from_words(source, words, candidate[1], candidate[2], group.head_label, score)
            tail = _entity_from_words(source, words, candidate[3], candidate[4], group.tail_label, score)
            if head is not None and tail is not None:
                relations.append(
                    Relation(head=head, tail=tail, label=group.name, score=score)
                )
        return relations


def _build_prompt(
    schema: ExtractionSchema,
) -> tuple[list[str], list[tuple[str, int]], list[_RelationGroup], list[tuple[str, RecordSpec, dict[str, int]]], int]:
    tokens: list[str] = []
    entity_queries: list[tuple[str, int]] = []
    relation_groups: list[_RelationGroup] = []
    record_groups: list[tuple[str, RecordSpec, dict[str, int]]] = []
    query = 0

    if schema.entities is not None:
        parent = "entities"
        for label, description in schema.entities.labels.items():
            if description:
                parent += f" [DESCRIPTION] {label}: {description}"
        tokens.extend(["(", "[P]", parent, "("])
        for label in schema.entities.labels:
            tokens.extend(["[E]", label])
            entity_queries.append((label, query))
            query += 1
        tokens.extend([")", ")"])

    if schema.relations is not None:
        for name, spec in schema.relations.relations.items():
            head_label = spec.head or "head"
            tail_label = spec.tail or "tail"
            parent = f"{name}: {spec.description}" if spec.description else name
            tokens.extend(["(", "[P]", parent, "("])
            tokens.extend(["[R]", head_label])
            head_query = query
            query += 1
            tokens.extend(["[R]", tail_label])
            tail_query = query
            query += 1
            tokens.extend([")", ")"])
            relation_groups.append(
                _RelationGroup(name, head_label, tail_label, head_query, tail_query)
            )

    if schema.records is not None:
        for record_type, spec in schema.records.records.items():
            parent = f"{record_type}: {spec.description}" if spec.description else record_type
            tokens.extend(["(", "[P]", parent, "("])
            field_queries: dict[str, int] = {}
            for field_name in spec.fields:
                tokens.extend(["[E]", field_name])
                field_queries[field_name] = query
                query += 1
            tokens.extend([")", ")"])
            record_groups.append((record_type, spec, field_queries))

    return tokens, entity_queries, relation_groups, record_groups, query


@dataclass(frozen=True)
class _Packed:
    input_ids: list[int]
    word_first: list[int]
    query_positions: list[int]


def _pack(tokenizer: Any, schema_tokens: list[str], words: list[_Word]) -> _Packed:
    combined = [*schema_tokens, "[SEP_TEXT]", *(word.text.lower() for word in words)]
    schema_len = len(schema_tokens)
    input_ids: list[int] = []
    word_first: list[int] = []
    query_positions: list[int] = []
    last_word = -1
    for index, token in enumerate(combined):
        position = len(input_ids)
        if index < schema_len:
            if token in {"[E]", "[R]"}:
                query_positions.append(position)
        elif index > schema_len:
            word_index = index - (schema_len + 1)
            if word_index != last_word:
                word_first.append(position)
                last_word = word_index
        input_ids.extend(encode(tokenizer, token))
    return _Packed(input_ids, word_first, query_positions)


def _split_words(text: str) -> list[_Word]:
    return [
        _Word(text=match.group(0), start=match.start(), end=match.end())
        for match in WORD_PATTERN.finditer(text)
    ]


def _normalize(text: str) -> str:
    if not text:
        return "."
    return text if text.endswith((".", "!", "?")) else text + "."


def _decode_spans(
    pair: np.ndarray,
    candidate_indices: np.ndarray,
    candidate_valid: np.ndarray,
    query: int,
    word_count: int,
    threshold: float,
    cap: int,
) -> list[_Span]:
    best: dict[tuple[int, int], float] = {}
    candidates = pair.shape[2]
    for candidate in range(candidates):
        if not bool(candidate_valid[0][query][candidate]):
            continue
        start = int(candidate_indices[0][query][candidate][0])
        end = int(candidate_indices[0][query][candidate][1])
        if not (0 <= start < end <= word_count):
            continue
        score = _sigmoid(float(pair[0][query][candidate]))
        if score >= threshold and score > best.get((start, end), -1.0):
            best[(start, end)] = score
    kept: list[_Span] = []
    for (start, end), score in sorted(best.items(), key=lambda item: -item[1]):
        if any(start < other.end_word and other.start_word < end for other in kept):
            continue
        kept.append(_Span(start, end, score))
        if len(kept) >= cap:
            break
    return kept


def _entity_from_span(source: str, words: list[_Word], span: _Span, label: str) -> Entity | None:
    return _entity_from_words(source, words, span.start_word, span.end_word, label, span.score)


def _entity_from_words(
    source: str,
    words: list[_Word],
    start_word: int,
    end_word: int,
    label: str,
    score: float,
) -> Entity | None:
    if not (0 <= start_word < end_word <= len(words)):
        return None
    start = words[start_word].start
    end = min(words[end_word - 1].end, len(source))
    if start >= end:
        return None
    return Entity(text=source[start:end], label=label, start=start, end=end, score=score)


def _span_distance(span: _Span, anchor: _Span) -> int:
    """Word distance from a field span to an anchor span."""
    if span.start_word < anchor.end_word and anchor.start_word < span.end_word:
        return 0
    return min(abs(span.start_word - anchor.start_word), abs(span.end_word - anchor.end_word))


def _nearest_span(spans: list[_Span], anchor: _Span) -> _Span | None:
    if not spans:
        return None
    return min(
        spans,
        key=lambda span: (
            _span_distance(span, anchor),
            span.start_word < anchor.start_word,
            -span.score,
            span.start_word,
        ),
    )


def _window_span(
    spans: list[_Span],
    anchor: _Span,
    next_anchor: _Span | None,
) -> _Span | None:
    """Pick the field span in the anchor's record window.

    Fields after an anchor and before the next anchor belong to that instance.
    This is what keeps multi-record fields from being assigned by global score
    order. Spans that precede the first anchor fall back to nearest-anchor.
    """
    if not spans:
        return None
    candidates = [
        span
        for span in spans
        if span.start_word >= anchor.start_word
        and (next_anchor is None or span.start_word < next_anchor.start_word)
    ]
    if candidates:
        return min(candidates, key=lambda span: (_span_distance(span, anchor), -span.score))
    return _nearest_span(spans, anchor)


def _assemble_record(
    source: str,
    words: list[_Word],
    record_type: str,
    spec: RecordSpec,
    field_queries: dict[str, int],
    decode: Any,
    options: ExtractionOptions,
) -> list[Record]:
    spans: dict[str, list[_Span]] = {}
    for field_name, query in field_queries.items():
        threshold = options.label_thresholds.get(field_name, options.record_threshold)
        spans[field_name] = decode(query, threshold)

    anchor_name = spec.anchor or ""
    anchors = spans.get(anchor_name, [])
    if spec.cardinality == "many" and anchor_name and anchors:
        ordered_anchors = sorted(anchors, key=lambda span: span.start_word)
        records: list[Record] = []
        for anchor_index, anchor in enumerate(ordered_anchors):
            next_anchor = (
                ordered_anchors[anchor_index + 1]
                if anchor_index + 1 < len(ordered_anchors)
                else None
            )
            fields: dict[str, Any] = {}
            evidence: dict[str, tuple[Entity, ...]] = {}
            scores: list[float] = []
            for field_name, field_spec in spec.fields.items():
                if field_name == anchor_name:
                    selected = anchor
                else:
                    field_spans = spans.get(field_name, [])
                    selected = _window_span(field_spans, anchor, next_anchor) if field_spans else None
                if selected is None:
                    fields[field_name] = None
                    continue
                entity = _entity_from_span(source, words, selected, field_name)
                if entity is None:
                    fields[field_name] = None
                    continue
                fields[field_name] = _field_value(entity.text, field_spec)
                evidence[field_name] = (entity,)
                scores.append(selected.score)
            if any(value is not None for value in fields.values()):
                records.append(
                    Record(
                        type=record_type,
                        fields=fields,
                        evidence=evidence,
                        score=max(scores) if scores else None,
                    )
                )
        return records

    count = max(1, len(anchors)) if spec.cardinality == "many" else 1
    records = []
    for index in range(count):
        fields = {}
        evidence = {}
        scores = []
        for field_name, field_spec in spec.fields.items():
            field_spans = spans.get(field_name, [])
            selected = field_spans[min(index, len(field_spans) - 1)] if field_spans else None
            if selected is None:
                fields[field_name] = None
                continue
            entity = _entity_from_span(source, words, selected, field_name)
            if entity is None:
                fields[field_name] = None
                continue
            fields[field_name] = _field_value(entity.text, field_spec)
            evidence[field_name] = (entity,)
            scores.append(selected.score)
        if any(value is not None for value in fields.values()):
            records.append(
                Record(
                    type=record_type,
                    fields=fields,
                    evidence=evidence,
                    score=max(scores) if scores else None,
                )
            )
    return records


def _field_value(text: str, spec: FieldSpec) -> Any:
    if spec.type == "bool":
        return text.strip().lower() in {"true", "yes", "sí", "si", "1"}
    if spec.type == "number":
        match = re.search(r"[-+]?\d+(?:[.,]\d+)?", text)
        if not match:
            return None
        value = match.group(0).replace(",", ".")
        return float(value) if "." in value else int(value)
    if spec.type == "enum":
        if spec.choices and text.strip() in spec.choices:
            return text.strip()
        return text
    if spec.type == "record":
        return None
    if spec.type == "list":
        return []
    return text


def _run_by_name(session: Any, feeds: dict[str, Any]) -> dict[str, Any]:
    output_names = [output.name for output in session.get_outputs()]
    values = session.run(None, feeds)
    return dict(zip(output_names, values, strict=False))


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


__all__ = ["Gliner25BoundaryAdapter"]
