"""Self-contained GLiNER2 span adapter.

The export from ``lion-ai/gliner2-base-v1-onnx`` contains encoder + span head::

    inputs : input_ids, attention_mask, text_positions, schema_positions, span_idx
    output : span_scores (1, fields, words, max_width)

Schema prompt::

    ( [P] entities ( [E] label ... ) ) [SEP_TEXT] words...
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..catalog import Capabilities
from ..engine import OnnxEngine
from ..errors import AdapterError
from ..options import ExtractionOptions
from ..results import Entity, TaskResult, Usage
from ..schema import ExtractionSchema

WORD_PATTERN = re.compile(
    r"(?:https?://[^\s]+|www\.[^\s]+)"
    r"|[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}"
    r"|@[a-z0-9_]+"
    r"|\w+(?:[-_]\w+)*"
    r"|\S",
    re.IGNORECASE | re.UNICODE,
)
SEP_TEXT = "[SEP_TEXT]"
MAX_WIDTH = 8


@dataclass(frozen=True)
class _Word:
    text: str
    start: int
    end: int


class Gliner2SpanAdapter:
    name = "gliner2_span"
    required_roles = frozenset({"model", "tokenizer"})
    capabilities = Capabilities(
        tasks=frozenset({"entities"}),
        architectures=frozenset({"span"}),
        decoders={"entities": frozenset({"span_grid"})},
        relation_input="text",
        record_modes=frozenset(),
        modalities=frozenset({"text"}),
        languages=("en", "multi"),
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
            raise AdapterError("GLiNER2 needs an OnnxEngine")
        if schema.entities is None:
            return TaskResult()
        words = _split_words(text)
        if not words:
            return TaskResult()
        labels = list(schema.entities.labels)
        feeds, positions = self._inputs(engine, words, labels)
        outputs = _run_by_name(engine.session("model"), feeds)
        scores = np.asarray(outputs["span_scores"])
        if scores.ndim != 4:
            raise AdapterError(f"unexpected GLiNER2 span_scores shape {scores.shape}")
        entities = _decode(scores, words, labels, text, options)
        return TaskResult(
            entities=tuple(entities),
            usage=Usage(input_tokens=int(feeds["input_ids"].shape[1]), estimated=True),
        )

    @staticmethod
    def _inputs(
        engine: OnnxEngine,
        words: list[_Word],
        labels: list[str],
    ) -> tuple[dict[str, np.ndarray], dict[str, list[int]]]:
        tokenizer = engine.tokenizer
        schema_tokens: list[str] = ["(", "[P]", "entities", "("]
        for label in labels:
            schema_tokens.append("[E]")
            schema_tokens.extend(str(label).split())
        schema_tokens.extend([")", ")"])
        full = [*schema_tokens, SEP_TEXT, *(word.text.lower() for word in words)]
        encoding = tokenizer.encode(full, is_pretokenized=True, add_special_tokens=False)
        token_ids = list(encoding.ids)
        word_ids = encoding.word_ids
        text_positions: list[int] = []
        schema_positions: list[int] = []
        schema_words = len(schema_tokens) + 1
        for index, word in enumerate(words):
            full_word = schema_words + index
            position = next(
                (tok for tok, word_id in enumerate(word_ids) if word_id == full_word),
                None,
            )
            if position is None:
                raise AdapterError(f"could not locate text word {word.text!r} in tokenizer output")
            text_positions.append(position)
        for index, token in enumerate(schema_tokens):
            if token in {"[P]", "[E]"}:
                position = next(
                    (tok for tok, word_id in enumerate(word_ids) if word_id == index),
                    None,
                )
                if position is None:
                    raise AdapterError(f"could not locate schema marker {token!r}")
                schema_positions.append(position)
        span_idx: list[list[int]] = []
        for start in range(len(words)):
            for width in range(1, MAX_WIDTH + 1):
                end = start + width
                span_idx.append([start, end - 1] if end <= len(words) else [0, 0])
        feeds = {
            "input_ids": np.asarray([token_ids], dtype=np.int64),
            "attention_mask": np.ones((1, len(token_ids)), dtype=np.int64),
            "text_positions": np.asarray(text_positions, dtype=np.int64),
            "schema_positions": np.asarray(schema_positions, dtype=np.int64),
            "span_idx": np.asarray([span_idx], dtype=np.int64),
        }
        return feeds, {"text": text_positions, "schema": schema_positions}


def _split_words(text: str) -> list[_Word]:
    lowered = text.lower()
    return [
        _Word(match.group(0), match.start(), match.end())
        for match in WORD_PATTERN.finditer(lowered)
    ]


def _decode(
    scores: np.ndarray,
    words: list[_Word],
    labels: list[str],
    text: str,
    options: ExtractionOptions,
) -> list[Entity]:
    result: list[Entity] = []
    fields = min(scores.shape[1], len(labels))
    for field_index in range(fields):
        label = labels[field_index]
        threshold = options.label_thresholds.get(label, options.entity_threshold)
        candidates: list[tuple[float, int, int]] = []
        for start in range(scores.shape[2]):
            for width_index in range(scores.shape[3]):
                score = float(scores[0, field_index, start, width_index])
                if score < threshold:
                    continue
                end = start + width_index
                if end >= len(words):
                    continue
                candidates.append((score, start, end))
        kept: list[tuple[float, int, int]] = []
        for candidate in sorted(candidates, key=lambda item: -item[0]):
            score, start, end = candidate
            if any(start <= other_end and other_start <= end for _, other_start, other_end in kept):
                continue
            kept.append(candidate)
        for score, start, end in sorted(kept, key=lambda item: (item[1], item[2])):
            start_char = words[start].start
            end_char = min(words[end].end, len(text))
            if start_char < end_char:
                result.append(
                    Entity(
                        text=text[start_char:end_char],
                        label=label,
                        start=start_char,
                        end=end_char,
                        score=score,
                    )
                )
    return result


def _run_by_name(session: Any, feeds: dict[str, Any]) -> dict[str, Any]:
    names = [output.name for output in session.get_outputs()]
    values = session.run(None, feeds)
    return dict(zip(names, values, strict=False))


__all__ = ["Gliner2SpanAdapter"]
